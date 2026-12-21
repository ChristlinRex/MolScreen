"""Parse, validate and standardize a SMILES string before any descriptor is computed.

Descriptors on a salt or hydrate (e.g. atorvastatin calcium) would be computed on the whole
multi-fragment string, inflating molecular weight and acceptor counts. We reduce to the parent
(largest organic fragment) first and record what was removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from app.schemas.chem import StandardizationInfo
from app.tools.chem.errors import ChemError, ErrorClass

RDLogger.DisableLog("rdApp.*")

# Elements RDKit's descriptor models were fitted on / are meaningful for.
ORGANIC_ELEMENTS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
MAX_HEAVY_ATOMS = 150  # beyond this we are in peptide / biologic territory
BEYOND_RO5_MW = 700.0
MACROCYCLE_RING_SIZE = 12


@dataclass
class StandardizedMol:
    mol: Chem.Mol
    info: StandardizationInfo
    stripped_fragments: list[str] = field(default_factory=list)


def _parse(smiles: str) -> Chem.Mol:
    smiles = (smiles or "").strip()
    if not smiles:
        raise ChemError(ErrorClass.INVALID_SMILES, "Empty SMILES string.")
    if len(smiles) > 2000:
        raise ChemError(ErrorClass.INVALID_SMILES, "SMILES string is too long.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ChemError(
            ErrorClass.INVALID_SMILES,
            f"Invalid SMILES {smiles[:80]!r}: it could not be parsed. Check for unbalanced brackets, "
            "unclosed rings or unknown atom symbols.",
        )
    if mol.GetNumAtoms() == 0:
        raise ChemError(ErrorClass.INVALID_SMILES, "SMILES describes an empty molecule.")
    return mol


def standardize(smiles: str) -> StandardizedMol:
    """Return the parent molecule plus notes about what was changed.

    Raises ChemError(INVALID_SMILES) for unparseable input and
    ChemError(UNSUPPORTED_STRUCTURE) for inorganics, metal complexes and very large molecules.
    """
    mol = _parse(smiles)
    notes: list[str] = []
    warnings: list[str] = []
    stripped: list[str] = []

    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        parent = chooser.choose(mol)
        parent_atoms = parent.GetNumHeavyAtoms()
        parent_smiles = Chem.MolToSmiles(parent)
        for frag in frags:
            fs = Chem.MolToSmiles(frag)
            if fs != parent_smiles:
                stripped.append(fs)
        # Sorted by atom count so the note is stable across runs.
        notes.append(
            f"Input had {len(frags)} fragments; descriptors computed on the parent "
            f"({parent_atoms} heavy atoms). Removed: {', '.join(sorted(set(stripped)))}."
        )
        mol = parent

    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        raise ChemError(
            ErrorClass.UNSUPPORTED_STRUCTURE,
            "No carbon atoms found: inorganic compounds are outside the scope of these screens.",
        )
    odd = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in ORGANIC_ELEMENTS})
    if odd:
        raise ChemError(
            ErrorClass.UNSUPPORTED_STRUCTURE,
            f"Contains elements outside the supported organic set ({', '.join(odd)}); "
            "metal complexes and organometallics are not supported.",
        )
    if mol.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        raise ChemError(
            ErrorClass.UNSUPPORTED_STRUCTURE,
            f"{mol.GetNumHeavyAtoms()} heavy atoms: peptides and biologics are out of scope.",
        )

    charged_before = sum(abs(a.GetFormalCharge()) for a in mol.GetAtoms())
    if charged_before:
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        if sum(abs(a.GetFormalCharge()) for a in mol.GetAtoms()) < charged_before:
            notes.append("Neutralized charges.")

    Chem.SanitizeMol(mol)

    from rdkit.Chem import Descriptors  # local import keeps module import cheap

    mw = Descriptors.MolWt(mol)
    if mw > BEYOND_RO5_MW:
        warnings.append(
            f"MW {mw:.0f} is well beyond the Rule-of-5 space; rule-based verdicts are less reliable."
        )
    ring_info = mol.GetRingInfo()
    if any(len(r) >= MACROCYCLE_RING_SIZE for r in ring_info.AtomRings()):
        warnings.append("Macrocycle detected; Rule-of-5 style filters often misclassify macrocycles.")

    return StandardizedMol(
        mol=mol,
        info=StandardizationInfo(
            input_smiles=smiles.strip(),
            parent_smiles=Chem.MolToSmiles(mol),
            notes=notes,
            warnings=warnings,
        ),
        stripped_fragments=stripped,
    )
