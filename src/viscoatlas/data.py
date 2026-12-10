"""Turns data/MASTER_DATA.csv into the feature matrix and the target.

Cleaning canonicalises SMILES, keeps liquid-phase data points, drops
non-positive viscosity and assigns temperature ranges. Morgan fingerprints
(radius 2, 2,048 bits) and Butina clustering at Tanimoto 0.70 give the clusters
of the cluster split. Reads data/MASTER_DATA.csv; writes the cache files.

The feature pool has 626 columns: 262 descriptors (217 of RDKit and 45
additional), 360 descriptor-temperature products (each of the 120 descriptors
that vary across the molecules times 1/T, ln T and 1/T^2) and 4 temperature
variables (T, 1/T, 1/T^2, ln T). The RDKit version fixes the descriptors.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, GraphDescriptors
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.ML.Cluster import Butina

from viscoatlas import config

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")
_LONGEST_CHAIN_STACK_CAP = 100_000


# SMILES, fingerprints, and Butina clustering
def canonicalize_smiles(s) -> Optional[str]:
    """RDKit canonical SMILES (input stripped of whitespace), or None."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    try:
        mol = Chem.MolFromSmiles(str(s).strip())
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None
    except Exception:
        return None


def canonicalize_series(series: pd.Series) -> pd.Series:
    """Canonical SMILES for each entry of a series."""
    return series.map(canonicalize_smiles)


def morgan_fingerprint(mol: Chem.Mol,
                       radius: int = config.MORGAN_RADIUS,
                       n_bits: int = config.MORGAN_NBITS):
    """Morgan fingerprint (Rogers & Hahn 2010); radius 2 is ECFP4."""
    try:
        gen = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)
        return gen.GetFingerprint(mol)
    except AttributeError:
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def _fps_for_smiles(canon_smiles: List[str]):
    """(fingerprints, positions that parsed) for a list of canonical SMILES."""
    fps, ok = [], []
    for i, smi in enumerate(canon_smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None:
            fps.append(morgan_fingerprint(mol))
            ok.append(i)
    return fps, ok


def butina_clusters(unique_canon_smiles: List[str],
                    threshold: float = config.TANIMOTO_THRESHOLD) -> np.ndarray:
    """Butina cluster id per unique canonical SMILES (Butina 1999).

    The distance cut is 1 - threshold. The ids are in the order of the input; a
    molecule that fails to parse gets its own cluster.
    """
    n = len(unique_canon_smiles)
    if n == 0:
        return np.array([], dtype=int)

    fps, ok = _fps_for_smiles(unique_canon_smiles)
    cluster_ids = np.full(n, -1, dtype=int)

    if fps:
        dists: List[float] = []
        for i in range(1, len(fps)):
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend(1.0 - s for s in sims)
        clusters = Butina.ClusterData(dists, len(fps),
                                      distThresh=1.0 - threshold, isDistData=True)
        for cid, members in enumerate(clusters):
            for m in members:
                cluster_ids[ok[m]] = cid

    next_id = int(cluster_ids.max()) + 1 if (cluster_ids >= 0).any() else 0
    for i in range(n):
        if cluster_ids[i] == -1:
            cluster_ids[i] = next_id
            next_id += 1
    return cluster_ids


def cluster_ids_for_rows(canon_series: pd.Series,
                         threshold: float = config.TANIMOTO_THRESHOLD) -> np.ndarray:
    """Butina cluster id per data point, from the sorted unique SMILES."""
    canon = canon_series.tolist()
    unique = sorted({c for c in canon if isinstance(c, str)})
    ids = butina_clusters(unique, threshold)
    smi_to_cluster = dict(zip(unique, ids))

    out = np.empty(len(canon), dtype=int)
    next_id = (int(ids.max()) + 1) if len(ids) else 0
    for i, c in enumerate(canon):
        if isinstance(c, str) and c in smi_to_cluster:
            out[i] = smi_to_cluster[c]
        else:
            out[i] = next_id
            next_id += 1
    return out


def max_tanimoto_to_reference(query_canon: List[str],
                              reference_canon: List[str]) -> np.ndarray:
    """Per query molecule, its maximum Tanimoto similarity to any reference
    molecule. NaN where no fingerprint could be built."""
    ref_fps, _ = _fps_for_smiles(list(reference_canon))
    out = np.full(len(query_canon), np.nan, dtype=float)
    if not ref_fps:
        return out
    for i, smi in enumerate(query_canon):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(morgan_fingerprint(mol), ref_fps)
        out[i] = float(max(sims)) if sims else np.nan
    return out


def md5_of_file(path: str, chunk_size: int = 2 ** 20) -> str:
    """MD5 hash of a file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


# Descriptors and descriptor-temperature products
def count_element(mol: Chem.Mol, atomic_num: int) -> int:
    """Number of atoms with the given atomic number (explicit atoms only)."""
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == atomic_num)


def _longest_carbon_chain(mol: Chem.Mol) -> int:
    """Longest chain of carbon atoms, by depth-first search; a lower bound if
    the stack cap is reached."""
    carbons = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C"]
    if not carbons:
        return 0
    adj: Dict[int, List[int]] = {c: [] for c in carbons}
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in adj and b in adj:
            adj[a].append(b)
            adj[b].append(a)

    best, truncated = 0, False
    for start in carbons:
        stack = [(start, frozenset({start}), 1)]
        while stack:
            if len(stack) > _LONGEST_CHAIN_STACK_CAP:
                truncated = True
                break
            node, seen, length = stack.pop()
            best = max(best, length)
            for nb in adj[node]:
                if nb not in seen:
                    stack.append((nb, seen | {nb}, length + 1))
        if truncated:
            break
    if truncated:
        logger.debug("_longest_carbon_chain hit the stack cap; value is a lower bound.")
    return best


# The 45 additional descriptors. The other 217 descriptors are the descriptor
# set of RDKit (rdkit.Chem.Descriptors). Counts are numbers of atoms or bonds;
# a fraction is a number between 0 and 1.
#
#   NumRings             number of rings
#   HBD                  number of hydrogen-bond donors
#   HBA                  number of hydrogen-bond acceptors
#   PEOE_VSA_0           surface area (A^2) of the atoms with a Gasteiger
#                        partial charge q < -0.30; the surface area is the
#                        Labute approximate surface area of RDKit
#   PEOE_VSA_1           the same for -0.30 <= q < -0.25
#   PEOE_VSA_2           the same for -0.25 <= q < -0.20
#   PEOE_VSA_3           the same for -0.20 <= q < -0.15
#   PEOE_VSA_4           the same for -0.15 <= q < -0.10
#   PEOE_VSA_5           the same for -0.10 <= q < -0.05
#   PEOE_VSA_6           the same for -0.05 <= q < 0
#   PEOE_VSA_7           the same for 0 <= q < 0.05
#   PEOE_VSA_8           the same for 0.05 <= q < 0.10
#   PEOE_VSA_9           the same for 0.10 <= q < 0.15
#   PEOE_VSA_10          the same for 0.15 <= q < 0.20
#   PEOE_VSA_11          the same for 0.20 <= q < 0.25
#   PEOE_VSA_12          the same for 0.25 <= q < 0.30
#   PEOE_VSA_13          the same for q >= 0.30
#   PEOE_VSA_sum         sum of PEOE_VSA_0 to PEOE_VSA_13 (A^2)
#   CarbonCount          number of carbon atoms
#   HydrogenCount        number of hydrogen atoms that are written as atoms of
#                        their own in the SMILES; the hydrogen atoms implied by
#                        the SMILES are counted by n_H
#   OxygenCount          number of oxygen atoms
#   NitrogenCount        number of nitrogen atoms
#   MW                   molecular weight (g/mol)
#   n_C                  number of carbon atoms
#   n_H                  number of hydrogen atoms
#   n_O                  number of oxygen atoms
#   n_N                  number of nitrogen atoms
#   n_S                  number of sulfur atoms
#   n_X                  number of halogen atoms (F, Cl, Br, I)
#   HC_ratio             n_H / n_C
#   Degree_Unsaturation  (2 n_C + 2 + n_N - n_H - n_X) / 2, the number of
#                        rings plus pi bonds
#   Longest_C_Chain      number of carbon atoms on the longest path of bonded
#                        carbon atoms that passes no atom twice
#   Branching_Index      n_C minus Longest_C_Chain, the number of carbon atoms
#                        outside the longest chain
#   Aromatic_Fraction    aromatic atoms divided by heavy atoms
#   SP3_Fraction         sp3 atoms divided by heavy atoms
#   Ring_Unsub_Fraction  share of the ring atoms that have no neighbor outside
#                        the rings (hydrogen not counted); 0 without a ring
#   Is_Unsub_Monocyclic  1 for one ring without a substituent, otherwise 0
#   n_NonRing_C          number of carbon atoms outside rings
#   NumEndocyclicCC      number of non-aromatic C=C double bonds in a ring
#   NumExocyclicCC       number of non-aromatic C=C double bonds outside the
#                        rings with at least one of the two atoms in a ring
#   RingSP2NonAromFrac   share of the ring carbon atoms that are sp2 and not
#                        aromatic; 0 without a ring
#   MinRingSize          number of atoms of the smallest ring; 0 without a ring
#   MaxRingSize          number of atoms of the largest ring; 0 without a ring
#   MeanRingSize         mean number of atoms per ring; 0 without a ring
#   NumAllylicC          number of sp3 carbon atoms bonded to a carbon atom of
#                        a non-aromatic C=C double bond
def _compute_rdkit_2d_descriptors(mols: List[Optional[Chem.Mol]],
                                  index: pd.Index) -> pd.DataFrame:
    """The 262 descriptors: the 217 of RDKit and the 45 additional ones listed
    above. A molecule that cannot be parsed gets NaN in every column."""
    records = []
    pc_failures = 0

    for mol in mols:
        row: Dict[str, float] = {}
        if mol is None:
            records.append(row)
            continue

        try:
            row.update(Descriptors.CalcMolDescriptors(mol))
        except Exception:
            pass

        try:
            row["NumRotatableBonds"]       = rdmd.CalcNumRotatableBonds(mol)
            row["NumRings"]                = rdmd.CalcNumRings(mol)
            row["NumAromaticRings"]        = rdmd.CalcNumAromaticRings(mol)
            row["NumAliphaticRings"]       = rdmd.CalcNumAliphaticRings(mol)
            row["NumSaturatedRings"]       = rdmd.CalcNumSaturatedRings(mol)
            row["NumAliphaticCarbocycles"] = rdmd.CalcNumAliphaticCarbocycles(mol)
            row["NumHeteroatoms"]          = rdmd.CalcNumHeteroatoms(mol)
            row["FractionCSP3"]            = rdmd.CalcFractionCSP3(mol)
            row["HeavyAtomCount"]          = mol.GetNumHeavyAtoms()
            row["BalabanJ"]                = GraphDescriptors.BalabanJ(mol)
            row["BertzCT"]                 = GraphDescriptors.BertzCT(mol)
            row["HallKierAlpha"]           = GraphDescriptors.HallKierAlpha(mol)
            row["LabuteASA"]               = Descriptors.LabuteASA(mol)
            row["ExactMolWt"]              = Descriptors.ExactMolWt(mol)
            row["HeavyAtomMolWt"]          = Descriptors.HeavyAtomMolWt(mol)
            row["TPSA"]                    = rdmd.CalcTPSA(mol)
            row["HBD"]                     = rdmd.CalcNumHBD(mol)
            row["HBA"]                     = rdmd.CalcNumHBA(mol)

            row["Chi0v"], row["Chi1v"] = Descriptors.Chi0v(mol), Descriptors.Chi1v(mol)
            row["Chi2v"], row["Chi3v"] = Descriptors.Chi2v(mol), Descriptors.Chi3v(mol)
            row["Chi4v"]               = Descriptors.Chi4v(mol)
            row["Chi0n"], row["Chi1n"] = Descriptors.Chi0n(mol), Descriptors.Chi1n(mol)
            row["Chi2n"], row["Chi3n"] = Descriptors.Chi2n(mol), Descriptors.Chi3n(mol)
            row["Chi4n"]               = Descriptors.Chi4n(mol)
            row["Kappa1"] = Descriptors.Kappa1(mol)
            row["Kappa2"] = Descriptors.Kappa2(mol)
            row["Kappa3"] = Descriptors.Kappa3(mol)

            peoe_vsa = rdmd.PEOE_VSA_(mol)
            for i, v in enumerate(peoe_vsa):
                row[f"PEOE_VSA_{i}"] = float(v)
            row["PEOE_VSA_sum"] = float(sum(peoe_vsa))

            row["CarbonCount"]   = count_element(mol, 6)
            row["HydrogenCount"] = count_element(mol, 1)
            row["OxygenCount"]   = count_element(mol, 8)
            row["NitrogenCount"] = count_element(mol, 7)
            row["MW"]            = row.get("MolWt", Descriptors.MolWt(mol))

            try:
                row["MaxAbsPartialCharge"] = Descriptors.MaxAbsPartialCharge(mol)
                row["MinAbsPartialCharge"] = Descriptors.MinAbsPartialCharge(mol)
            except Exception:
                row["MaxAbsPartialCharge"] = np.nan
                row["MinAbsPartialCharge"] = np.nan
                pc_failures += 1
        except Exception:
            pass

        try:
            mol_h = Chem.AddHs(mol)
            atoms = mol_h.GetAtoms()
            n_C = sum(1 for a in atoms if a.GetSymbol() == "C")
            n_H = sum(1 for a in atoms if a.GetSymbol() == "H")
            n_O = sum(1 for a in atoms if a.GetSymbol() == "O")
            n_N = sum(1 for a in atoms if a.GetSymbol() == "N")
            n_S = sum(1 for a in atoms if a.GetSymbol() == "S")
            n_X = sum(1 for a in atoms if a.GetSymbol() in ("F", "Cl", "Br", "I"))
            n_heavy = mol.GetNumHeavyAtoms()

            row["n_C"], row["n_H"] = n_C, n_H
            row["n_O"], row["n_N"] = n_O, n_N
            row["n_S"], row["n_X"] = n_S, n_X
            row["HC_ratio"]            = (n_H / n_C) if n_C > 0 else np.nan
            row["Degree_Unsaturation"] = (2 * n_C + 2 + n_N - n_H - n_X) / 2.0
            row["Longest_C_Chain"]     = _longest_carbon_chain(mol)
            row["Branching_Index"]     = max(0, n_C - row["Longest_C_Chain"])

            n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
            row["Aromatic_Fraction"] = n_arom / n_heavy if n_heavy else 0.0
            n_sp3 = sum(1 for a in mol.GetAtoms()
                        if a.GetHybridization() == Chem.HybridizationType.SP3)
            row["SP3_Fraction"] = n_sp3 / n_heavy if n_heavy else 0.0

            ring_info = mol.GetRingInfo()
            if ring_info.NumRings() > 0:
                ring_atoms = set().union(*ring_info.AtomRings())
                n_ring_atoms = len(ring_atoms)
                n_unsub = sum(
                    1 for idx in ring_atoms
                    if all(n.GetIdx() in ring_atoms
                           for n in mol.GetAtomWithIdx(idx).GetNeighbors()
                           if n.GetAtomicNum() > 1)
                )
                row["Ring_Unsub_Fraction"] = n_unsub / n_ring_atoms
                row["Is_Unsub_Monocyclic"] = int(
                    ring_info.NumRings() == 1 and n_unsub == n_ring_atoms)
            else:
                ring_atoms = set()
                row["Ring_Unsub_Fraction"] = 0.0
                row["Is_Unsub_Monocyclic"] = 0
            row["n_NonRing_C"] = sum(
                1 for a in mol.GetAtoms()
                if a.GetAtomicNum() == 6 and not a.IsInRing())

            n_endo_cc = sum(
                1 for b in mol.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE and b.IsInRing()
                and not b.GetIsAromatic()
                and b.GetBeginAtom().GetAtomicNum() == 6
                and b.GetEndAtom().GetAtomicNum() == 6)
            row["NumEndocyclicCC"] = n_endo_cc
            n_exo_cc = sum(
                1 for b in mol.GetBonds()
                if b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing()
                and not b.GetIsAromatic()
                and b.GetBeginAtom().GetAtomicNum() == 6
                and b.GetEndAtom().GetAtomicNum() == 6
                and (b.GetBeginAtom().IsInRing() or b.GetEndAtom().IsInRing()))
            row["NumExocyclicCC"] = n_exo_cc

            ring_C = [a for a in mol.GetAtoms()
                      if a.GetIdx() in ring_atoms and a.GetAtomicNum() == 6]
            if ring_C:
                n_ring_sp2 = sum(
                    1 for a in ring_C
                    if a.GetHybridization() == Chem.HybridizationType.SP2
                    and not a.GetIsAromatic())
                row["RingSP2NonAromFrac"] = n_ring_sp2 / len(ring_C)
            else:
                row["RingSP2NonAromFrac"] = 0.0

            ring_sizes = [len(r) for r in ring_info.AtomRings()]
            row["MinRingSize"]  = float(min(ring_sizes)) if ring_sizes else 0.0
            row["MaxRingSize"]  = float(max(ring_sizes)) if ring_sizes else 0.0
            row["MeanRingSize"] = float(np.mean(ring_sizes)) if ring_sizes else 0.0

            allylic = set()
            for b in mol.GetBonds():
                if (b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic()
                        and b.GetBeginAtom().GetAtomicNum() == 6
                        and b.GetEndAtom().GetAtomicNum() == 6):
                    for a in (b.GetBeginAtom(), b.GetEndAtom()):
                        for nb in a.GetNeighbors():
                            if (nb.GetIdx() not in (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                                    and nb.GetAtomicNum() == 6
                                    and nb.GetHybridization() == Chem.HybridizationType.SP3):
                                allylic.add(nb.GetIdx())
            row["NumAllylicC"] = float(len(allylic))
        except Exception as e:
            logger.debug("Chemistry features failed: %s", e)

        records.append(row)

    df = pd.DataFrame(records, index=index)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    if pc_failures:
        logger.warning("Partial-charge descriptors failed for %d molecules.", pc_failures)
    all_nan = df.columns[df.isna().all()].tolist()
    if all_nan:
        logger.warning("%d descriptors are all-NaN (dropped downstream).", len(all_nan))
    return df


def _build_cross_terms(base_df: pd.DataFrame, T: np.ndarray,
                       skip_constant: bool = True) -> pd.DataFrame:
    """Descriptor-temperature products: each descriptor times 1/T, ln T, 1/T^2.

    Non-numeric and all-NaN descriptors are skipped. With `skip_constant`,
    descriptors that are constant over all data points are skipped.
    """
    factors = {"_x_invT": 1.0 / T, "_x_logT": np.log(T), "_x_invT2": 1.0 / (T * T)}
    assert tuple(factors) == config.CROSS_SUFFIXES, \
        "the product families differ from config.CROSS_SUFFIXES"

    cross, skipped = {}, 0
    for col in base_df.columns:
        vals = base_df[col].to_numpy()
        if not np.issubdtype(vals.dtype, np.number):
            skipped += 1
            continue
        finite = vals[np.isfinite(vals)]
        if finite.size == 0 or (skip_constant and finite.std() == 0):
            skipped += 1
            continue
        for suffix, factor in factors.items():
            cross[f"{col}{suffix}"] = vals * factor
    if skipped:
        logger.info("Descriptor-temperature products: skipped %d constant/non-numeric "
                    "base columns.", skipped)
    return pd.DataFrame(cross, index=base_df.index)


def generate_pool(df: pd.DataFrame, random_state: int = config.SEED,
                  skip_constant: bool = True,
                  include_cross_terms: bool = True) -> pd.DataFrame:
    """Feature pool for `df`: descriptors, products and temperature variables.

    `random_state` is not used. `include_cross_terms=False` leaves out the
    products. Uses the canonical SMILES column, or the raw SMILES if absent.
    """
    if config.CANON_COL in df.columns:
        smiles_list = df[config.CANON_COL].tolist()
    else:
        smiles_list = df[config.SMILES_COL].tolist()
        logger.warning("No %s column; using raw SMILES.", config.CANON_COL)

    unique = list(dict.fromkeys(smiles_list))
    smi_to_mol = {s: Chem.MolFromSmiles(str(s).strip()) for s in unique}
    mols = [smi_to_mol.get(s) for s in smiles_list]
    n_failed = sum(1 for m in mols if m is None)
    if n_failed:
        logger.warning("%d SMILES failed to parse.", n_failed)
    logger.info("2D pool: %d unique molecules from %d rows.", len(unique), len(smiles_list))

    base = _compute_rdkit_2d_descriptors(mols, df.index)
    logger.info("  base descriptors: %d", base.shape[1])

    T = df[config.T_COL].to_numpy(dtype=float)
    if include_cross_terms:
        cross = _build_cross_terms(base, T, skip_constant=skip_constant)
        logger.info("  descriptor-temperature products: %d (%d per family)",
                    cross.shape[1], cross.shape[1] // len(config.CROSS_SUFFIXES))
    else:
        cross = pd.DataFrame(index=df.index)
        logger.info("  no descriptor-temperature products (product-free pool).")

    combined = pd.concat([base, cross], axis=1)
    core = {"T_K": T, "inv_T": 1.0 / T, "log_T": np.log(T), "inv_T2": 1.0 / (T * T)}
    assert tuple(core) == config.CORE_T_COLUMNS, "core temperature columns drifted"
    for name, values in core.items():
        combined[name] = values

    logger.info("  final pool: %d columns (%d base + %d products + %d temperature).",
                combined.shape[1], base.shape[1], cross.shape[1], len(core))
    return combined


# Temperature ranges and sample weights
def assign_temperature_bins(temperatures, bins=None) -> pd.Series:
    """Temperature range label per temperature (K); ranges are [low, high).

    NaN where no range matches (T below 0). A temperature of 273.15 K is not
    in the cold range.
    """
    if bins is None:
        bins = config.TEMPERATURE_BINS
    t = pd.Series(np.asarray(temperatures, dtype=float),
                  index=getattr(temperatures, "index", None))
    out = pd.Series(index=t.index, dtype="object")
    for label, (lo, hi) in bins.items():
        out[(t >= lo) & (t < hi)] = label
    return out


def is_cold(temperatures) -> np.ndarray:
    """True where the temperature (K) is below 273.15 K; 273.15 K is not cold."""
    return np.asarray(temperatures, dtype=float) < config.COLD_CUTOFF_K


def compute_joint_weights(df: pd.DataFrame,
                          temp_col: str = "temp_bin",
                          class_col: str = config.CLASS_COL,
                          cold_multiplier: float = config.COLD_MULTIPLIER,
                          cap: float = config.WEIGHT_CAP,
                          cold_min_count: int = config.COLD_MIN_COUNT) -> np.ndarray:
    """Sample weights inversely proportional to the number of data points in
    each combination of chemical class and temperature range, with a cap.

    The cap is the largest weight divided by the mean weight (`cap`). With
    `cold_multiplier` above 1, the weights of the cold combinations with at
    least `cold_min_count` data points are multiplied by it before the cap.
    """
    joint = df[temp_col].astype(str) + "__" + df[class_col].astype(str)
    counts = joint.value_counts()
    w_joint = 1.0 / counts
    w_joint = w_joint / w_joint.mean()
    w = w_joint.reindex(joint).to_numpy(copy=True)

    if cold_multiplier > 1.0:
        cold_mask = (df[temp_col].astype(str) == config.COLD_T_LABEL).values
        cell_counts = counts.reindex(joint).values
        eligible = cold_mask & (cell_counts >= cold_min_count)
        w[eligible] *= cold_multiplier

    w = w / w.mean()
    for _ in range(100):
        w_next = np.clip(w, a_min=None, a_max=cap * w.mean())
        if np.allclose(w_next, w):
            break
        w = w_next
    w = w / w.mean()
    assert np.isfinite(w).all(), "NaN/Inf in sample weights."
    return w


# Load, clean, and the cache
def load_and_clean(input_csv: str = config.INPUT_CSV) -> pd.DataFrame:
    """Load MASTER_DATA.csv and return the cleaned data points.

    Keeps liquid data points with the required columns, T above 0 K and
    positive viscosity (mPa·s), a valid SMILES and a temperature range.
    """
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    try:
        df = pd.read_csv(input_csv)
    except UnicodeDecodeError:
        df = pd.read_csv(input_csv, encoding="latin1")

    if config.PHASE_COL in df.columns:
        df = df[df[config.PHASE_COL] == "Liquid"].copy()

    required = [config.SMILES_COL, config.TARGET_COLUMN, config.T_COL, config.CLASS_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"MASTER_DATA.csv missing required columns: {missing}")

    df = df.dropna(subset=required).copy()

    df[config.CLASS_COL] = df[config.CLASS_COL].astype(str).str.strip().str.lower()
    unknown = sorted(set(df[config.CLASS_COL]) - set(config.CLASS_ORDER))
    if unknown:
        logger.warning("Chemical Class values outside CLASS_ORDER (kept in overall "
                       "metrics, absent from every per-class table): %s", unknown)

    df[config.T_COL] = pd.to_numeric(df[config.T_COL], errors="coerce")
    df[config.TARGET_COLUMN] = pd.to_numeric(df[config.TARGET_COLUMN], errors="coerce")
    df = df.dropna(subset=[config.T_COL, config.TARGET_COLUMN]).copy()

    bad_T = df[config.T_COL] <= 0
    if bad_T.any():
        logger.warning("Dropping %d rows with T_K <= 0.", int(bad_T.sum()))
        df = df[~bad_T].copy()

    if config.USE_LOG_TARGET:
        df = df[df[config.TARGET_COLUMN] > 0].copy()

    logger.info("Canonicalising SMILES...")
    df[config.CANON_COL] = canonicalize_series(df[config.SMILES_COL])
    n_bad = int(df[config.CANON_COL].isna().sum())
    if n_bad:
        logger.warning("%d rows failed SMILES canonicalisation; dropping.", n_bad)
        df = df[df[config.CANON_COL].notna()].copy()

    df["temp_bin"] = assign_temperature_bins(df[config.T_COL])
    df = df.dropna(subset=["temp_bin"]).copy()

    df = df.reset_index(drop=True)
    logger.info("Clean dataset: %d rows | %d molecules | %d classes",
                len(df), df[config.CANON_COL].nunique(), df[config.CLASS_COL].nunique())
    return df


def make_target(df: pd.DataFrame) -> pd.Series:
    """Target: ln eta (eta in mPa·s) if USE_LOG_TARGET, else eta."""
    if config.USE_LOG_TARGET:
        return pd.Series(np.log(df[config.TARGET_COLUMN].to_numpy()),
                         index=df.index, name=config.TARGET_COLUMN)
    return df[config.TARGET_COLUMN].copy()


def _write_manifest(path: str, csv_hash: str, n_rows: int, n_features: int) -> None:
    """Write the cache manifest (data hash, sizes, run configuration)."""
    manifest = {
        "csv_path": os.path.abspath(config.INPUT_CSV),
        "csv_md5": csv_hash,
        "n_rows": int(n_rows),
        "n_features": int(n_features),
        **config.RUN_CONFIG.to_dict(),
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    os.replace(tmp, path)


def _read_manifest(path: str) -> Optional[dict]:
    """Read the cache manifest; None if missing or unreadable."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def cache_is_valid(csv_hash: str) -> Tuple[bool, str]:
    """(valid, reason): the cache files exist and the manifest matches the
    data hash, target, temperature ranges and feature pipeline version."""
    paths = (config.PRECOMPUTE_X, config.PRECOMPUTE_DF, config.PRECOMPUTE_Y)
    if not all(os.path.exists(p) for p in paths):
        return False, "one or more cache parquets missing"
    mf = _read_manifest(config.PRECOMPUTE_MANIFEST)
    if mf is None:
        return False, "missing/unreadable manifest"

    checks = {
        "csv_md5": csv_hash,
        "target_column": config.TARGET_COLUMN,
        "use_log_target": config.USE_LOG_TARGET,
        "feature_pipeline_version": config.FEATURE_PIPELINE_VERSION,
    }
    reasons = [f"{k} changed" for k, v in checks.items() if mf.get(k) != v]

    def _bins(v):
        return [[str(a), float(b), float(c)] for a, b, c in (v or [])]

    if _bins(mf.get("temperature_bins")) != _bins(config.RUN_CONFIG.temperature_bins):
        reasons.append("temperature_bins changed")
    return (not reasons), ("OK" if not reasons else "; ".join(reasons))


def precompute_or_load(force: bool = False
                       ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """(X_full, df_clean, y_full), built and cached if needed.

    The manifest is written last.
    """
    csv_hash = md5_of_file(config.INPUT_CSV)

    if not force:
        valid, reason = cache_is_valid(csv_hash)
        if valid:
            logger.info("Using validated precompute cache.")
            X = pd.read_parquet(config.PRECOMPUTE_X)
            df = pd.read_parquet(config.PRECOMPUTE_DF)
            y = pd.read_parquet(config.PRECOMPUTE_Y).iloc[:, 0]
            assert X.index.equals(df.index) and X.index.equals(y.index)
            return X, df, y
        logger.info("Cache invalid/missing: %s", reason)

    df = load_and_clean()
    logger.info("Generating 2D feature pool...")
    X = generate_pool(df, random_state=config.SEED)
    y = make_target(df)

    X = X.loc[df.index]
    y = y.loc[df.index]

    keep_cols = [config.SMILES_COL, config.CANON_COL, config.T_COL,
                 config.TARGET_COLUMN, "temp_bin", config.CLASS_COL]
    keep_cols += [c for c in config.OPTIONAL_META_COLS if c in df.columns]

    X.to_parquet(config.PRECOMPUTE_X)
    df[keep_cols].to_parquet(config.PRECOMPUTE_DF)
    y.to_frame(name=config.TARGET_COLUMN).to_parquet(config.PRECOMPUTE_Y)

    Xc = pd.read_parquet(config.PRECOMPUTE_X)
    yc = pd.read_parquet(config.PRECOMPUTE_Y)
    dfc = pd.read_parquet(config.PRECOMPUTE_DF)
    assert Xc.shape == X.shape and Xc.index.equals(yc.index) and Xc.index.equals(dfc.index)
    assert config.CANON_COL in dfc.columns

    _write_manifest(config.PRECOMPUTE_MANIFEST, csv_hash,
                    n_rows=len(df), n_features=X.shape[1])
    logger.info("Precompute done: %d rows x %d features.", len(df), X.shape[1])
    return X, df[keep_cols], y
