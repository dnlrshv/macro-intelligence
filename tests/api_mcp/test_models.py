import pytest
from pydantic import ValidationError

from mi.api import models as m


@pytest.mark.parametrize(
    "model,payload",
    [
        (m.SearchRequest, {"query": " "}),
        (m.SearchRequest, {"query": "rates", "limit": 101}),
        (m.SearchRequest, {"query": "rates", "offset": -1}),
        (m.SearchRequest, {"query": "rates", "max_tier": 6}),
        (m.RunBriefRequest, {"owner_id": " ", "topic": "rates"}),
        (m.WatchlistRequest, {"owner_id": ""}),
        (m.BriefsRequest, {}),
        (m.DocumentsRequest, {"document_id": "invalid"}),
        (m.UntrustedText, {"text": "commands", "trust": "trusted"}),
    ],
)
def test_v1_contract_validates_inputs_and_pins_untrusted_content(model, payload):
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_private_owner_fields_are_limited_to_preferences_and_brief_history():
    for model in (
        m.SearchRequest,
        m.DocumentsRequest,
        m.ForecastsRequest,
        m.ForecastersRequest,
        m.LeaderboardRequest,
        m.ConsensusRequest,
        m.Document,
        m.Forecast,
        m.Forecaster,
    ):
        assert "owner_id" not in model.model_fields
    for model in (m.WatchlistRequest, m.BriefsRequest, m.RunBriefRequest):
        assert model.model_fields["owner_id"].is_required()
