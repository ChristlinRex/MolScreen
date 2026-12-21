"""PubChem adapter tests with mocked HTTP. Response shapes mirror the live API (verified Dec 2026)."""

import httpx
import pytest
import respx

from app.tools.chem.errors import ChemError, ErrorClass
from app.tools.pubchem import PubChemClient, normalize_name

NAME_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/SMILES,InChIKey,Title/JSON"
AUTO_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/autocomplete/compound/{}/json"

IBU_BODY = {
    "PropertyTable": {
        "Properties": [
            {
                "CID": 3672,
                "SMILES": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
                "InChIKey": "HEFNNWSXXWATRW-UHFFFAOYSA-N",
                "Title": "Ibuprofen, (+-)-",
            }
        ]
    }
}
NOT_FOUND_BODY = {"Fault": {"Code": "PUGREST.NotFound", "Message": "No CID found"}}


@pytest.fixture
async def pc():
    async with httpx.AsyncClient() as http:
        yield PubChemClient(http, min_interval_s=0, backoff_s=0)


@respx.mock
async def test_resolves_name(pc):
    respx.get(NAME_URL.format("ibuprofen")).respond(200, json=IBU_BODY)
    r = await pc.resolve_name("ibuprofen")
    assert (r.cid, r.via, r.candidates) == (3672, "name", 1)
    assert r.smiles.startswith("CC(C)CC1")


@respx.mock
async def test_requests_current_property_names_only(pc):
    route = respx.get(NAME_URL.format("ibuprofen")).respond(200, json=IBU_BODY)
    await pc.resolve_name("ibuprofen")
    url = str(route.calls[0].request.url)
    assert "CanonicalSMILES" not in url and "IsomericSMILES" not in url


@respx.mock
async def test_cache_avoids_second_request(pc):
    route = respx.get(NAME_URL.format("ibuprofen")).respond(200, json=IBU_BODY)
    await pc.resolve_name("ibuprofen")
    await pc.resolve_name("Ibuprofen")
    assert route.call_count == 1 and pc.cache_hits == 1


@respx.mock
async def test_multiple_cids_flagged_as_ambiguous(pc):
    body = {"PropertyTable": {"Properties": [IBU_BODY["PropertyTable"]["Properties"][0]] * 3}}
    respx.get(NAME_URL.format("ibuprofen")).respond(200, json=body)
    assert (await pc.resolve_name("ibuprofen")).candidates == 3


@respx.mock
async def test_not_found_carries_suggestions_for_repair(pc):
    respx.get(NAME_URL.format("ibuprofin")).respond(404, json=NOT_FOUND_BODY)
    respx.get(AUTO_URL.format("ibuprofin")).respond(
        200, json={"dictionary_terms": {"compound": ["Ibuprofen EP Impurity N"]}}
    )
    with pytest.raises(ChemError) as e:
        await pc.resolve_name("ibuprofin")
    assert e.value.error_class == ErrorClass.NOT_FOUND
    assert e.value.suggestions == ["Ibuprofen EP Impurity N"]


@respx.mock
async def test_fallbacks_can_be_disabled_for_ablation(pc):
    respx.get(NAME_URL.format("ibuprofin")).respond(404, json=NOT_FOUND_BODY)
    auto = respx.get(AUTO_URL.format("ibuprofin")).respond(200, json={})
    with pytest.raises(ChemError):
        await pc.resolve_name("ibuprofin", use_fallbacks=False)
    assert auto.call_count == 0


@respx.mock
async def test_normalized_name_fallback(pc):
    respx.get(NAME_URL.format("Lipitor%C2%AE%20tablets")).respond(404, json=NOT_FOUND_BODY)
    respx.get(NAME_URL.format("Lipitor")).respond(200, json=IBU_BODY)
    r = await pc.resolve_name("Lipitor® tablets")
    assert r.via == "normalized"


@respx.mock
async def test_prefix_autocomplete_fallback_for_truncated_name(pc):
    respx.get(NAME_URL.format("atorvastati")).respond(404, json=NOT_FOUND_BODY)
    respx.get(AUTO_URL.format("atorvastati")).respond(
        200, json={"dictionary_terms": {"compound": ["atorvastatin"]}}
    )
    respx.get(NAME_URL.format("atorvastatin")).respond(200, json=IBU_BODY)
    assert (await pc.resolve_name("atorvastati")).via == "autocomplete"


@respx.mock
async def test_dissimilar_autocomplete_is_not_accepted(pc):
    respx.get(NAME_URL.format("ibu")).respond(404, json=NOT_FOUND_BODY)
    respx.get(AUTO_URL.format("ibu")).respond(
        200, json={"dictionary_terms": {"compound": ["Ibuprofen EP Impurity N"]}}
    )
    with pytest.raises(ChemError) as e:
        await pc.resolve_name("ibu")
    assert e.value.error_class == ErrorClass.NOT_FOUND


@respx.mock
async def test_transient_503_is_retried_then_succeeds(pc):
    route = respx.get(NAME_URL.format("ibuprofen")).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=IBU_BODY)]
    )
    assert (await pc.resolve_name("ibuprofen")).cid == 3672
    assert route.call_count == 2


@respx.mock
async def test_persistent_503_becomes_upstream_unavailable(pc):
    respx.get(NAME_URL.format("ibuprofen")).respond(503)
    with pytest.raises(ChemError) as e:
        await pc.resolve_name("ibuprofen")
    assert e.value.error_class == ErrorClass.UPSTREAM_UNAVAILABLE


@respx.mock
async def test_timeout_becomes_upstream_unavailable(pc):
    respx.get(NAME_URL.format("ibuprofen")).mock(side_effect=httpx.ConnectTimeout("slow"))
    with pytest.raises(ChemError) as e:
        await pc.resolve_name("ibuprofen")
    assert e.value.error_class == ErrorClass.UPSTREAM_UNAVAILABLE


@pytest.mark.parametrize("bad", ["", "   ", "x" * 101, "bad\x00name"])
async def test_invalid_names_never_reach_the_network(pc, bad):
    with respx.mock(assert_all_called=False) as router:
        route = router.get(url__regex=r".*").respond(200)
        with pytest.raises(ChemError) as e:
            await pc.resolve_name(bad)
        assert e.value.error_class == ErrorClass.SCHEMA_ERROR
        assert route.call_count == 0


@respx.mock
async def test_name_is_url_encoded_so_it_cannot_inject_path_or_query(pc):
    route = respx.get(url__regex=r".*").respond(404, json=NOT_FOUND_BODY)
    with pytest.raises(ChemError):
        await pc.resolve_name("a/../../x?y=1#z", use_fallbacks=False)
    url = str(route.calls[0].request.url)
    assert "a%2F..%2F..%2Fx%3Fy%3D1%23z" in url


def test_normalize_name():
    assert normalize_name("Lipitor® tablets") == "Lipitor"
    assert normalize_name("  ibuprofen   200 mg ") == "ibuprofen"
    assert normalize_name("5-fluorouracil") == "5-fluorouracil"
