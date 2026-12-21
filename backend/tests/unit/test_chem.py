"""Chemistry tests anchored to independently published values (PubChem computed properties and
the QED literature), not to RDKit's own output."""

import pytest

from app.tools.chem import rules
from app.tools.chem.draw import mol_to_svg
from app.tools.chem.errors import ChemError, ErrorClass
from app.tools.chem.standardize import standardize

IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ATORVASTATIN = "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O"
ATORVASTATIN_CALCIUM = (
    "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC([O-])=O."
    "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC([O-])=O."
    "[Ca+2]"
)


def metric(result, name):
    return next(m for m in result.metrics if m.name == name)


def test_ibuprofen_matches_published_values():
    mol = standardize(IBUPROFEN).mol
    lip = rules.lipinski(mol)
    assert metric(lip, "MW").value == pytest.approx(206.28, abs=0.05)  # PubChem
    assert lip.passed and lip.violation_count == 0
    veb = rules.veber(mol)
    assert metric(veb, "TPSA").value == pytest.approx(37.3, abs=0.1)  # PubChem
    assert veb.passed
    assert rules.qed(mol).score == pytest.approx(0.82, abs=0.01)


def test_aspirin_qed_matches_literature():
    mol = standardize(ASPIRIN).mol
    assert rules.qed(mol).score == pytest.approx(0.55, abs=0.01)  # Bickerton et al.
    assert metric(rules.veber(mol), "TPSA").value == pytest.approx(63.6, abs=0.1)  # PubChem


def test_atorvastatin_is_a_known_rule_of_five_violator():
    lip = rules.lipinski(standardize(ATORVASTATIN).mol)
    assert metric(lip, "MW").value == pytest.approx(558.6, abs=0.2)  # PubChem
    assert metric(lip, "MW").violated
    assert metric(lip, "logP").violated  # published ClogP is also > 5
    assert lip.violation_count == 2 and lip.passed is False
    assert "MW 558.65 > 500" in lip.explanations


def test_salt_is_reduced_to_parent_before_descriptors():
    salt = standardize(ATORVASTATIN_CALCIUM)
    free = standardize(ATORVASTATIN)
    assert salt.info.parent_smiles == free.info.parent_smiles
    assert any("fragments" in n for n in salt.info.notes)
    assert metric(rules.lipinski(salt.mol), "MW").value == pytest.approx(558.6, abs=0.2)


def test_veber_flags_flexibility():
    veb = rules.veber(standardize(ATORVASTATIN).mol)
    assert veb.passed is False
    assert metric(veb, "RotB").violated and not metric(veb, "TPSA").violated


def test_qed_has_no_pass_fail():
    q = rules.qed(standardize(IBUPROFEN).mol)
    assert q.passed is None and 0 <= q.score <= 1


@pytest.mark.parametrize("bad", ["", "   ", "not a smiles", "C(C", "c1ccccc"])
def test_invalid_smiles_rejected(bad):
    with pytest.raises(ChemError) as e:
        standardize(bad)
    assert e.value.error_class == ErrorClass.INVALID_SMILES


def test_cisplatin_is_unsupported():
    with pytest.raises(ChemError) as e:
        standardize("N.N.Cl[Pt]Cl")
    assert e.value.error_class == ErrorClass.UNSUPPORTED_STRUCTURE


def test_organometallic_is_unsupported():
    with pytest.raises(ChemError) as e:
        standardize("C[Hg]Cl")
    assert e.value.error_class == ErrorClass.UNSUPPORTED_STRUCTURE


def test_huge_molecule_is_unsupported():
    with pytest.raises(ChemError) as e:
        standardize("C" * 200)
    assert e.value.error_class == ErrorClass.UNSUPPORTED_STRUCTURE


def test_beyond_ro5_and_macrocycle_warnings():
    assert any("beyond" in w for w in standardize("C" * 55).info.warnings)
    assert any("Macrocycle" in w for w in standardize("C1CCCCCCCCCCC1").info.warnings)
    assert standardize(IBUPROFEN).info.warnings == []


def test_svg_is_generated():
    svg = mol_to_svg(standardize(IBUPROFEN).mol)
    assert svg.lstrip().startswith("<?xml") or "<svg" in svg
