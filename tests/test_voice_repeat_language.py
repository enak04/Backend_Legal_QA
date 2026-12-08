"""
Regression tests for regional-language voice consultations:

1. A follow-up question must not be asked again after the client answered it in
   Hindi (or another regional language) that the deterministic parser cannot read.
2. A Telugu voice turn must not flip the conversation into Bengali when Whisper
   writes Telugu speech in the wrong script.
"""

from __future__ import annotations

import io
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from conversation.followup import extract_facts
from conversation.state import add_assistant_message, add_user_message
from database.models import ConversationRecord, Mode
from services.intake_service import OpenAIIntakeService
from services.language import LOCALIZED_SYSTEM_QUESTIONS
from services.voice_service import WHISPER_SCRIPT_PROMPTS, VoiceService


def _mock_chat_response(data: dict):
    choice = MagicMock()
    choice.message.content = json.dumps(data)
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _ready_payload(state: str | None = "Telangana", city: str | None = "Hyderabad") -> dict:
    return {
        "case": {"domain": "employment", "summary": "Client terminated and salary withheld"},
        "jurisdiction": {"country": "India", "state": state, "city": city},
        "is_ready_for_qa": True,
        "followup_question": None,
        "direct_legal_answer": None,
    }


@pytest.mark.asyncio
class TestNoRepeatedQuestionsInHindi:
    async def test_employment_type_question_not_repeated_after_hindi_answer(self):
        service = OpenAIIntakeService(api_key="sk-test-key")
        state = ConversationRecord(mode=Mode.ACTIONABLE, language="hi")
        state.facts["language"] = "hi"

        hindi_q = LOCALIZED_SYSTEM_QUESTIONS["employment_type"]["hi"]
        add_user_message(state, "मेरी कंपनी ने मुझे नौकरी से निकाल दिया और मेरा वेतन नहीं दिया")
        add_assistant_message(state, hindi_q, original_content=hindi_q)
        add_user_message(state, "हाँ, मैं वहीं पांच साल से काम कर रहा था")  # answer the parser cannot classify

        with patch.object(
            service._client.chat.completions, "create", new_callable=AsyncMock,
            return_value=_mock_chat_response(_ready_payload()),
        ):
            res = await service.analyze_turn(state, "हाँ, मैं वहीं पांच साल से काम कर रहा था")

        if res.followup_question:
            assert res.followup_question != hindi_q
            assert "employment_type" not in service._infer_question_fact_keys(res.followup_question)

    async def test_jurisdiction_question_not_repeated_in_hindi(self):
        service = OpenAIIntakeService(api_key="sk-test-key")
        state = ConversationRecord(mode=Mode.ACTIONABLE, language="hi")
        state.facts["language"] = "hi"

        jur_q = LOCALIZED_SYSTEM_QUESTIONS["jurisdiction"]["hi"]
        add_user_message(state, "मेरी सरकारी नौकरी चली गई और 2 लाख रुपये बकाया है")
        add_assistant_message(state, jur_q, original_content=jur_q)
        add_user_message(state, "मैं अपने गाँव में रहता हूँ")

        with patch.object(
            service._client.chat.completions, "create", new_callable=AsyncMock,
            return_value=_mock_chat_response(_ready_payload(state=None, city=None)),
        ):
            res = await service.analyze_turn(state, "मैं अपने गाँव में रहता हूँ")

        if res.followup_question:
            assert res.followup_question != jur_q
            assert "jurisdiction" not in service._infer_question_fact_keys(res.followup_question)

    async def test_asked_question_is_recorded(self):
        service = OpenAIIntakeService(api_key="sk-test-key")
        state = ConversationRecord(mode=Mode.ACTIONABLE, language="hi")
        state.facts["language"] = "hi"
        add_user_message(state, "मेरी कंपनी ने मुझे निकाल दिया, मैं हैदराबाद, तेलंगाना में हूँ और 50000 रुपये वेतन बकाया है")

        with patch.object(
            service._client.chat.completions, "create", new_callable=AsyncMock,
            return_value=_mock_chat_response(_ready_payload()),
        ):
            res = await service.analyze_turn(state, state.messages[-1].content)

        assert res.followup_question == LOCALIZED_SYSTEM_QUESTIONS["employment_type"]["hi"]
        assert "employment_type" in state.facts["asked_fact_keys"]

    @pytest.mark.filterwarnings("ignore::pytest.PytestWarning")
    def test_hindi_and_telugu_employment_answers_are_extracted(self):
        assert extract_facts("प्राइवेट कंपनी में था")["employment_type"] == "private"
        assert extract_facts("गैर-सरकारी संस्था")["employment_type"] == "private"
        assert extract_facts("सरकारी विभाग में")["employment_type"] == "government"
        assert extract_facts("ప్రైవేట్ కంపెనీ")["employment_type"] == "private"
        assert extract_facts("ప్రభుత్వ ఉద్యోగం")["employment_type"] == "government"


@pytest.mark.asyncio
class TestTeluguDoesNotFlipToBengali:
    async def test_explicit_telugu_whisper_fallback_stays_telugu(self):
        mock_openai = AsyncMock()
        transcription = MagicMock()
        transcription.text = "আমার মালিক আমাকে তাড়িয়ে দিয়েছে"  # Whisper wrote Bengali script
        mock_openai.audio.transcriptions.create.return_value = transcription
        service = VoiceService(openai_client=mock_openai)

        with patch.object(service, "transcribe_with_iitm", side_effect=Exception("IITM down")):
            res = await service.transcribe_audio(b"RIFF", language="te", preferred_provider="iitm")

        assert res["language"] == "te"
        kwargs = mock_openai.audio.transcriptions.create.call_args.kwargs
        assert "language" not in kwargs  # still never send unsupported 'te'
        assert kwargs["prompt"] == WHISPER_SCRIPT_PROMPTS["te"]

    async def test_auto_mode_uses_conversation_language_as_script_hint(self):
        mock_openai = AsyncMock()
        transcription = MagicMock()
        transcription.text = "నా యజమాని నన్ను తొలగించారు"
        mock_openai.audio.transcriptions.create.return_value = transcription
        service = VoiceService(openai_client=mock_openai)

        res = await service.transcribe_audio(b"RIFF", language="auto", hint_language="te")

        assert res["language"] == "te"
        kwargs = mock_openai.audio.transcriptions.create.call_args.kwargs
        assert "language" not in kwargs
        assert kwargs["prompt"] == WHISPER_SCRIPT_PROMPTS["te"]

    async def test_auto_mode_without_hint_sends_no_prompt(self):
        mock_openai = AsyncMock()
        transcription = MagicMock()
        transcription.text = "मुझे नौकरी से निकाल दिया"
        mock_openai.audio.transcriptions.create.return_value = transcription
        service = VoiceService(openai_client=mock_openai)

        await service.transcribe_audio(b"RIFF", language="auto")

        kwargs = mock_openai.audio.transcriptions.create.call_args.kwargs
        assert "prompt" not in kwargs

    async def test_audio_endpoint_keeps_selected_telugu(self, test_client):
        create_resp = await test_client.post(
            "/api/conversations", json={"mode": "actionable", "language": "te"},
        )
        conv_id = create_resp.json()["conversation_id"]

        with patch("services.voice_service.voice_service.transcribe_audio", new_callable=AsyncMock) as mock_transcribe:
            mock_transcribe.return_value = {
                "text": "আমার মালিক আমাকে তাড়িয়ে দিয়েছে",
                "language": "bn",
                "language_name": "Bengali",
                "provider": "whisper",
            }
            response = await test_client.post(
                f"/api/conversations/{conv_id}/audio",
                files={"file": ("voice.wav", io.BytesIO(b"x"), "audio/wav")},
                data={"language": "te"},
            )

        assert response.status_code == 200
        assert response.json()["language"] == "te"
        assert mock_transcribe.call_args.kwargs["hint_language"] == "te"


@pytest.mark.asyncio
class TestTeluguLoopAndTranscriptionModels:
    async def test_llm_does_not_reask_problem_and_location_in_telugu(self):
        service = OpenAIIntakeService(api_key="sk-test-key")
        state = ConversationRecord(mode=Mode.ACTIONABLE, language="te")
        state.facts["language"] = "te"

        ask = "మీ సమస్య ఏమిటి? మీరు ఎక్కడ ఉంటున్నారు?"
        add_user_message(state, "నమస్కారం")
        add_assistant_message(state, ask, original_content=ask)
        add_user_message(state, "మా యజమాని నాకు రెండు నెలల జీతం ఇవ్వలేదు, నేను హైదరాబాద్ లో ఉంటాను")

        payload = {
            "case": {"domain": "general", "summary": ""},
            "jurisdiction": {"country": "India", "state": None, "city": None},
            "is_ready_for_qa": False,
            "followup_question": "అయ్యో, మీకు ఏం జరిగింది? మీ ఊరు ఏది?",
            "direct_legal_answer": None,
        }
        with patch.object(
            service._client.chat.completions, "create", new_callable=AsyncMock,
            return_value=_mock_chat_response(payload),
        ):
            res = await service.analyze_turn(state, state.messages[-1].content)

        assert res.followup_question != payload["followup_question"]

    async def test_gpt_transcribe_is_tried_first_with_language_hint(self):
        mock_openai = AsyncMock()
        transcription = MagicMock()
        transcription.text = "నా యజమాని నన్ను తొలగించారు"
        mock_openai.audio.transcriptions.create.return_value = transcription
        service = VoiceService(openai_client=mock_openai)

        with patch.object(service, "transcribe_with_iitm", side_effect=Exception("IITM 404")):
            res = await service.transcribe_audio(b"RIFF", language="te")

        assert res["text"] == "నా యజమాని నన్ను తొలగించారు"
        kwargs = mock_openai.audio.transcriptions.create.call_args.kwargs
        assert kwargs["model"] == "gpt-transcribe"
        assert kwargs["extra_body"] == {"languages": ["te"]}
        assert "language" not in kwargs

    async def test_falls_back_to_whisper_when_new_models_unavailable(self):
        transcription = MagicMock()
        transcription.text = "నా యజమాని నన్ను తొలగించారు"

        async def fake_create(**kwargs):
            if kwargs["model"] != "whisper-1":
                raise Exception("model_not_found")
            return transcription

        mock_openai = AsyncMock()
        mock_openai.audio.transcriptions.create.side_effect = fake_create
        service = VoiceService(openai_client=mock_openai)

        with patch.object(service, "transcribe_with_iitm", side_effect=Exception("IITM 404")):
            res = await service.transcribe_audio(b"RIFF", language="te")

        assert res["text"] == "నా యజమాని నన్ను తొలగించారు"
        assert res["language"] == "te"
        models_tried = [c.kwargs["model"] for c in mock_openai.audio.transcriptions.create.call_args_list]
        assert models_tried == ["gpt-transcribe", "gpt-4o-transcribe", "whisper-1"]
