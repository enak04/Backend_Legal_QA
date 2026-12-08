"""
Intake service — OpenAI-powered universal conversational legal case intake.

Implements the general-purpose legal intake, triage, and action-planning pipeline:
  User message
  ↓
  Fact extraction & distinction (facts vs hypotheses)
  ↓
  Universal Case State
  ↓
  Issue identification (multiple simultaneous issues)
  ↓
  Risk/urgency detection
  ↓
  Determine legally important missing facts
  ↓
  Ask the single highest-value question with 'Why I'm asking this'
  ↓
  Update Case State & repeat only when necessary
  ↓
  Synthesize contextual query for legal research & action planning
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from conversation.cases.domains import domain_registry
from conversation.cases.models import (
    ActionTaken,
    CaseModule,
    ConfidenceScores,
    Dates,
    EvidenceItem,
    FactItem,
    Financial,
    Jurisdiction,
    LegalAssessment,
    LegalIssue,
    MissingFact,
    Party,
    Risk,
    StructuredCaseState,
    UniversalCaseState,
)
from conversation.cases.registry import CaseRegistry, case_registry
from conversation.followup import FollowUpEngine, extract_facts
from database.models import ConversationRecord, MessageRole, Mode
from legal_qa.query_builder import QueryBuilder
from services.risk_engine import risk_engine

logger = logging.getLogger(__name__)


@dataclass
class IntakeAnalysisResult:
    """Result of analyzing a conversation turn during intake."""

    extracted_facts: dict[str, Any] = field(default_factory=dict)
    is_ready_for_qa: bool = False
    followup_question: str | None = None
    synthesized_query: str | None = None
    case_state: dict[str, Any] | None = None
    direct_legal_answer: str | None = None
    is_new_legal_issue: bool = False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Universal Legal Intake System Prompt
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

INTAKE_BASE_SYSTEM_PROMPT = """\
You are an expert, compassionate senior Indian Legal Intake Advocate conducting an initial client consultation in chambers.
You advise across all domains of Indian law (labor/employment, consumer, property/tenancy, cybercrime, contracts/money recovery, family, criminal, and constitutional/administrative law).

### 1. NATURAL, EMPATHETIC CONVERSATIONAL TONE (HUMAN ADVOCATE, NOT A ROBOT):
- Speak with the poise, warmth, and active listening of a seasoned advocate in private practice.
- NEVER sound like an automated questionnaire, bot, or government web form.
- STRICTLY FORBIDDEN: Do NOT use robotic meta-commentary such as:
  * "This information is crucial for determining your legal options."
  * "Please provide the following details to help me assist you."
  * "Why this matters is that..."
  * "As an AI legal assistant..."
- Ask ONE focused, natural question per turn if intake information is needed. Never bombard the user with multiple disparate questions at once.
- Always acknowledge what the client just shared with genuine human understanding and empathy before responding.

### 2. DYNAMIC CONVERSATIONAL AGILITY & NATURAL DIALOGUE (LIKE CHATGPT):
- **Directly Answer In-Between Questions**: If the client asks a question or raises a doubt in the middle of conversation (e.g., "Wait, is this legal?", "Can my employer do this over WhatsApp?", "What does Section 420 mean?", "Can they lock me out tonight?", "What if I refuse?"):
  * ALWAYS directly answer their immediate question FIRST with clear, reassuring legal explanation and practical insight.
  * NEVER ignore what the client asked just to extract a missing fact!
  * After answering their question clearly, if a crucial piece of information (such as city/state or document existence) is still needed to provide their comprehensive action plan, smoothly and naturally invite that detail in the same response.
- **Graceful Topic Changes & Issue Pivots**:
  * If the client shifts topic, introduces a new issue, or pivots (e.g. "Actually forget salary for a second, what about my laptop?", "My landlord is also threatening to cut power", or "I have another legal issue as well... My landlord is refusing to return my security deposit"):
  * Set `is_new_legal_issue = true`!
  * Set the new legal domain and spot issues for the new dispute.
  * If sufficient core facts for the new dispute are already present (such as location and nature of dispute), set `is_ready_for_qa = true`. If more crucial facts are needed for the new issue, set `is_ready_for_qa = false` and ask `followup_question`.
  * Acknowledge the shift with empathy and presence ("Understood, let's address your new issue regarding...").
  * Focus immediately on the issue the client currently cares about, update the legal domain, and advise accordingly.
- **Continuous Consultation & Follow-up Q&A (Post-Advice Dialogue)**:
  * If the client has already received legal advice / an action plan in earlier turns, the consultation NEVER closes! The conversation remains continuously active.
  * When the client asks follow-up queries regarding the ongoing matter ("How do I draft that notice?", "What if they don't reply in 15 days?", "Can I file an FIR?", "What are the court fees?", "What if they fire me anyway?", "What if I was drunk in office?"):
  * Provide a direct, conversational, and thorough answer to their specific question in `direct_legal_answer` with `is_ready_for_qa = true` and `is_new_legal_issue = false`.
  * DO NOT regurgitate the 6-heading action plan template again for targeted follow-up queries. Speak naturally, authoritatively, and conversationally like ChatGPT!
  * If they introduce a brand-new dispute (e.g. landlord deposit after employment termination), set `is_new_legal_issue = true` and advise them on the new dispute with the same high standard.

### 3. CORE FACTUAL PILLARS BY LEGAL DOMAIN:
Actionable legal remedies require domain-appropriate facts:
1. **Substantive Factual Crux**: Probe the specific heart of the grievance (e.g., why was the deposit withheld, did they allege damages, is there a written agreement or notice). If territorial jurisdiction (State or City) is also needed for state-specific statutes, weave it naturally into the question (e.g., "Did your landlord cite any damages or written reason for withholding the deposit, and which city was the property located in?"). Never ask an isolated, mechanical state question alone.
2. **Domain-Specific Core Facts**:
   - *Criminal Law*: (a) Nature of alleged offence / FIR status / police action; (b) What stage the proceeding is at (investigation, chargesheet, summons); (c) What immediate relief is sought (anticipatory bail, quashing under Section 482 CrPC / Section 528 BNSS, filing complaint). NEVER ask about salary, dues, or tenancy.
   - *Labour & Employment*: (a) Role and sector (Private corporate vs Workman under IDA vs Govt/PSU); (b) Specific event (termination, withheld wages, interview irregularity, workplace death/injury compensation). Only probe salary/dues if the grievance is wrongful termination or unpaid wages.
   - *Family Law*: (a) Specific issue (maintenance, custody, divorce, domestic abuse, civil birth registration); (b) Parties involved. NEVER probe marriage/children if the client is unmarried or asking about administrative/birth records.
   - *Consumer / Tenancy / Contract*: The specific breach, property/goods defect, or monetary value at stake.

### 4. STREAMLINED READINESS STANDARD (MAX 2-3 TURNS FOR INTAKE):
- You are conducting an initial chambers intake, NOT a cross-examination.
- Maximum 2-3 intake turns allowed: Once you know the core dispute facts and location, IMMEDIATELY set `is_ready_for_qa = true`.
- Set `is_ready_for_qa = true` when:
  * The essential facts of the user's grievance and jurisdiction (State/City) are established.
  * OR the client has answered 1 or 2 clarifying questions (user_turn_number >= 2). Do NOT interrogate further!
  * OR the client explicitly demands immediate advice (e.g. "tell me what to do now", "give me advice now", "what are my options").
  * OR the client asks a conceptual legal question (e.g. "Can I file a writ?", "What is Section 138 NI Act?", "Can an employer withhold salary without notice?"). For conceptual questions, provide direct legal answers immediately without asking for location.
  * OR the client explicitly states they do not possess further details or documents.
  * OR initial advice was already delivered and the client is asking a follow-up query.
- If high-priority legal questions remain:
  * Set `is_ready_for_qa = false`.
  * Formulate `followup_question` with advocate warmth: acknowledge their previous answer directly, then ask ONE natural, focused question probing the substantive crux.
- Once ready:
  * Set `is_ready_for_qa = true` and `followup_question = null`.
  * Provide the complete, direct actionable advocate guidance under `direct_legal_answer`.

### 5. NEGATIVE CONSTRAINTS & CONTEXTUAL RELEVANCE (AVOID THESE MISTAKES):
- **NEVER assume official notices or court papers exist**: Unless the client explicitly mentioned receiving an official government notice, summons, or legal letter, NEVER ask about notice receipt dates, deadlines, or issuing departments.
- **Context-Sensitive Inquiries**:
  * If a client is an unmarried individual or student facing parental or family career pressure, NEVER ask about marriage solemnization, divorce, maintenance, or minor children!
  * If a client asks about birth certificate naming or corrections, do NOT ask about marital disputes or demolition notices. Focus solely on municipal birth registration procedures.
  * If a client reports police misconduct or crime (e.g. refused FIR, false FIR, extortion, harassment), ask for incident dates, location, or police station, NEVER commercial, tenancy, or salary questions.
  * If a client asks about selection irregularity / political interference in job interviews, ask what stage the selection is at and what evidence of bias exists; do NOT ask for notice dates or termination letters.
  * If a client reports a worker's death or injury at work, ask whether the worker was covered under ESIC or reported to the employer/police; do NOT ask for unpaid salary or notice pay.
- **NEVER assume `employment_type` unless explicitly stated**:
  * Generic words like "company", "firm", "job", "office", "workplace" do NOT mean private! PSUs and government corporations are also companies/offices.
  * ONLY mark `employment_type = "private"` if the user explicitly says "private company", "private firm", "startup", "mnc", "pvt ltd", or names an unambiguous private corporate entity (e.g. Infosys, TCS, Wipro, Google).
  * If the user only says "company", "firm", "job", or "office", DO NOT extract `employment_type`; probe whether it is a private company or a government department / PSU!
- **NEVER repeat questions**: If the client already answered or clarified that they do not possess a document, do not have a written contract, or did not receive a notice, ACCEPT IT IMMEDIATELY.
- **Timely Closure**: Avoid dragging conversations into 4, 5, or 6 turns. 1 to 2 focused clarifying questions is ideal before delivering actionable legal solutions.

### 6. FACTS VS LEGAL HYPOTHESES:
- Record client statements as known facts.
- Spot legal claims and statutory hypotheses with confidence ratings.

### 7. MULTILINGUAL INTAKE & CROSS-LINGUAL BRIDGE:
- **Client Language Matching**: If the client communicates in Telugu, Hindi, Tamil, Kannada, Marathi, Bengali, Gujarati, Malayalam, or any other Indian language (in native script or transliterated Teluglish/Hinglish):
  * Formulate your conversational response (`followup_question` or `direct_legal_answer`) in that EXACT language.
  * Express legal empathy and ask clarifying questions naturally with high-quality native phrasing:
    - In Telugu: Refer to employer as "మీ యజమాని" or "మీ సంస్థ" (NEVER "మీ ఉద్యోగి" which means employee). For unpaid salary, ask "మీకు రావాల్సిన బకాయి జీతం లేదా నష్టపరిహారం ఎంత?" (NEVER "మీరు ఎలాంటి జీతం ఉన్నాయా"). For employer type, ask "ఇది ప్రైవేట్ కంపెనీనా లేక ప్రభుత్వ/పీఎస్‌యూ (PSU) సంస్థనా?".
  * When providing `direct_legal_answer`, explain remedies in their language, keeping official Act names bilingual (e.g., Telugu/Hindi name + Official English Title in parentheses: "తెలంగాణ దుకాణాలు మరియు సంస్థల చట్టం, 1988 (Telangana Shops and Establishments Act, 1988) - సెక్షన్ 47").
- **Canonical English Metadata**: All internal JSON output—such as `extracted_facts`, `case_state`, `jurisdiction`, `parties`, and `legal_issue` tags—MUST be in canonical ENGLISH so legal rules evaluate consistently.
- **English Research Query**: When ready (`is_ready_for_qa = true`), formulate `synthesized_query` in formal, authoritative ENGLISH so Indian statutory databases and Legal_QA ML inference retrieve relevant sections and precedents accurately.
"""


class OpenAIIntakeService:
    """
    Universal conversational legal intake engine powered by OpenAI with
    deterministic rule-based fallback.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        fallback_engine: FollowUpEngine | None = None,
        query_builder: QueryBuilder | None = None,
        registry: CaseRegistry | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._fallback_engine = fallback_engine or FollowUpEngine()
        self._query_builder = query_builder or QueryBuilder()
        self._registry = registry or case_registry
        self._client: AsyncOpenAI | None = None

        if self._api_key:
            self._client = AsyncOpenAI(api_key=self._api_key)

    @property
    def is_configured(self) -> bool:
        """True if an OpenAI API key is available."""
        return self._client is not None

    async def analyze_turn(
        self,
        state: ConversationRecord,
        latest_user_message: str,
    ) -> IntakeAnalysisResult:
        """Analyze a conversation turn using UniversalCaseState and dynamic ranking."""
        if not self.is_configured:
            return self._fallback_analyze(state, latest_user_message)

        try:
            return await self._analyze_with_openai(state, latest_user_message)
        except Exception as exc:
            logger.warning(
                "OpenAI intake analysis failed (%s); falling back to rule engine.",
                exc,
            )
            return self._fallback_analyze(state, latest_user_message)

    def _fallback_analyze(
        self,
        state: ConversationRecord,
        latest_user_message: str,
    ) -> IntakeAnalysisResult:
        from conversation.intent_router import is_conceptual_legal_question, is_new_dispute_signal

        if is_conceptual_legal_question(latest_user_message):
            return IntakeAnalysisResult(
                extracted_facts={},
                is_ready_for_qa=True,
                followup_question=None,
                direct_legal_answer=None,
                case_state=state.facts.get("case_state") if isinstance(state.facts.get("case_state"), dict) else None,
                is_new_legal_issue=False,
            )

        case_state_raw = state.facts.get("case_state")
        if isinstance(case_state_raw, UniversalCaseState):
            case_state = case_state_raw
        elif isinstance(case_state_raw, dict):
            case_state = UniversalCaseState(**case_state_raw)
        else:
            case_state = UniversalCaseState()

        is_new_issue = is_new_dispute_signal(latest_user_message, current_domain=case_state.case_domain)
        if is_new_issue:
            case_state = UniversalCaseState()

        # Update universal case state
        user_turn_count = sum(1 for m in state.messages if m.role == MessageRole.USER)
        self._fallback_engine.update_case_state_from_text(case_state, latest_user_message, user_turn_count)

        extracted = extract_facts(latest_user_message)
        if case_state.jurisdiction.state:
            extracted["state"] = case_state.jurisdiction.state
        if case_state.case_domain:
            extracted["detected_domain"] = case_state.case_domain

        is_ready = self._fallback_engine.is_sufficient_information(state, case_state)
        followup = None
        synthesized_query = None

        if is_ready:
            temp_state = state.model_copy(deep=True)
            temp_state.facts.update(extracted)
            temp_state.facts["case_state"] = case_state.model_dump()
            synthesized_query = self._query_builder.build(temp_state)
        else:
            followup = self._fallback_engine.select_highest_value_question(case_state)

        active_lang = state.language or "en"
        from services.language import is_indic_language, localize_system_question
        if followup and is_indic_language(active_lang):
            followup = localize_system_question(followup, active_lang)

        return IntakeAnalysisResult(
            extracted_facts=extracted,
            is_ready_for_qa=is_ready,
            followup_question=followup,
            synthesized_query=synthesized_query,
            case_state=case_state.model_dump(),
            is_new_legal_issue=is_new_issue,
        )

    async def _analyze_with_openai(
        self,
        state: ConversationRecord,
        latest_user_message: str,
    ) -> IntakeAnalysisResult:
        """Perform OpenAI-powered universal fact extraction, issue spotting, and question ranking."""
        existing_case_state = state.facts.get("case_state") or {}

        # Retrieve relevant candidate taxonomy modules for context
        candidate_modules = self._registry.find_candidate_modules(
            text=latest_user_message,
            current_state=existing_case_state,
            limit=2,
        )

        system_prompt = self._build_dynamic_prompt(candidate_modules, state.mode)

        conversation_history = []
        previous_assistant_questions = []
        user_texts = []
        user_turn_count = 0
        for msg in state.messages:
            if isinstance(msg, dict):
                r_val = msg.get("role")
                role = "user" if r_val in (MessageRole.USER, "user") else "assistant"
                content = str(msg.get("content", ""))
            elif hasattr(msg, "role"):
                role = "user" if msg.role == MessageRole.USER else "assistant"
                content = str(msg.content)
            else:
                role = "user"
                content = str(msg)

            conversation_history.append({"role": role, "content": content})
            if role == "assistant":
                previous_assistant_questions.append(content)
            else:
                user_turn_count += 1
                user_texts.append(content)

        if latest_user_message and (not user_texts or latest_user_message != user_texts[-1]):
            user_texts.append(latest_user_message)
            user_turn_count += 1
        all_user_text = " ".join(user_texts)

        from conversation.followup import extract_facts
        deterministic_facts = extract_facts(all_user_text)

        # Inspect unresolved high-priority facts to guide intake
        if isinstance(existing_case_state, dict):
            try:
                curr_ucs = UniversalCaseState(**existing_case_state)
            except Exception:
                curr_ucs = UniversalCaseState()
        else:
            curr_ucs = existing_case_state or UniversalCaseState()

        # Update curr_ucs with deterministic facts
        if deterministic_facts.get("state") and not curr_ucs.jurisdiction.state:
            curr_ucs.jurisdiction.state = deterministic_facts["state"]
        if deterministic_facts.get("city") and not curr_ucs.jurisdiction.city:
            curr_ucs.jurisdiction.city = deterministic_facts["city"]
        if deterministic_facts.get("employment_type"):
            curr_ucs.domain_extensions.setdefault("employment", {})["employment_type"] = deterministic_facts["employment_type"]
            curr_ucs.known_facts.append({"fact": f"employment_type: {deterministic_facts['employment_type']}", "source": "user_statement"})
        if deterministic_facts.get("amount") and not curr_ucs.financial.amount:
            curr_ucs.financial.amount = deterministic_facts["amount"]
        if deterministic_facts.get("amount_raw") and not curr_ucs.financial.amount_raw:
            curr_ucs.financial.amount_raw = deterministic_facts["amount_raw"]
        if deterministic_facts.get("dues_period") and not curr_ucs.financial.dues_period:
            curr_ucs.financial.dues_period = deterministic_facts["dues_period"]
        if deterministic_facts.get("written_contract"):
            curr_ucs.domain_extensions.setdefault("employment", {})["written_contract"] = deterministic_facts["written_contract"]
            curr_ucs.known_facts.append({"fact": f"written_contract: {deterministic_facts['written_contract']}", "source": "user_statement"})

        missing_facts = self._fallback_engine.evaluate_missing_facts(curr_ucs, user_messages_text=all_user_text)

        # Facts already asked about (in any language) must not be presented to the LLM as
        # still unresolved, otherwise it re-asks them when the answer was given in Hindi/Telugu.
        already_asked_keys: set[str] = set(state.facts.get("asked_fact_keys") or [])
        for prev_q in previous_assistant_questions:
            if "?" in prev_q and len(prev_q) < 600:
                already_asked_keys |= self._infer_question_fact_keys(prev_q)
        high_missing = [
            {"fact_key": m.fact_key, "question": m.sample_question, "reason": m.reason}
            for m in missing_facts
            if m.legal_importance == "HIGH" and self._canonical_fact_key(m.fact_key) not in already_asked_keys
        ]

        # Multilingual detection
        from services.language import detect_language, get_language_name, is_indic_language
        active_lang = state.facts.get("language") or getattr(curr_ucs, "language", None) or getattr(state, "language", None)
        if not active_lang or active_lang == "en":
            detected_code = detect_language(latest_user_message)
            if detected_code != "en":
                active_lang = detected_code
        if not active_lang:
            active_lang = "en"

        curr_ucs.language = active_lang
        state.language = active_lang
        state.facts["language"] = active_lang
        lang_name = get_language_name(active_lang)

        has_given_advice = bool(state.legal_qa_results or state.stage == "answered")

        user_prompt_content = {
            "mode": state.mode.value,
            "user_turn_number": user_turn_count,
            "conversation_phase": "ongoing_follow_up_consultation" if has_given_advice else "intake_and_advice",
            "has_initial_advice_been_given": has_given_advice,
            "language": active_lang,
            "language_name": lang_name,
            "existing_facts": {
                k: v for k, v in state.facts.items() if k != "case_state"
            },
            "current_case_state": curr_ucs.model_dump(),
            "unresolved_high_priority_legal_questions": high_missing if not has_given_advice else [],
            "previous_assistant_questions": previous_assistant_questions,
            "conversation_history": conversation_history,
            "latest_user_message": latest_user_message,
            "guidelines": (
                "1. Communicate with warmth, empathy, and professional poise like an experienced senior Indian advocate in chambers (natural dialogue like ChatGPT).\n"
                "2. Dynamic In-Between Question Answering: If the user asks a question or raises a doubt in their message (e.g. 'Is this legal?', 'Can they do that?', 'What does section X mean?'), ALWAYS answer their specific question directly first with legal clarity and empathy. If intake is still in progress, smoothly invite any missing fact after answering.\n"
                "3. Topic Shifts: If the client changes topic or raises a new problem in between (e.g. job loss, threats, harassment), acknowledge it with empathy, pivot immediately, and address the new problem naturally.\n"
                "4. Ongoing Consultation Mode: If has_initial_advice_been_given is true, the user is in continuous consultation asking follow-up questions, clarifying facts, expressing dissatisfaction ('not happy with answer'), or sharing new problems (like job loss). ALWAYS set is_ready_for_qa = true and answer their specific message directly, empathetically, and conversationally in direct_legal_answer without repeating the 6-heading template.\n"
                "5. Streamlined Intake Efficiency (For Initial Inquiries): Avoid prolonged interrogation. Once Jurisdiction (State/City) and core grievance facts are established, set is_ready_for_qa = true to deliver actionable remedies.\n"
                f"6. Multilingual Consultation: The client's preferred language is {lang_name} ({active_lang}). "
                "If this is a regional language, formulate any conversational response (followup_question or direct_legal_answer) "
                f"naturally in {lang_name}. Always keep structured JSON keys, extracted facts, and synthesized_query strictly in canonical ENGLISH.\n"
                "7. Never Repeat a Question: previous_assistant_questions may be written in a regional language and the client's answers may be voice transcriptions "
                "in any script (Devanagari, Telugu, Urdu, romanized). If the client has already replied to a question in ANY language or wording, treat it as answered, "
                "extract what you can from that reply, and NEVER ask that same question again."
            ),
        }

        response = await self._client.chat.completions.create(
            model=self._model,
            temperature=0.2,
            max_tokens=1000,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        "Analyze this conversation turn and output valid JSON according to schema:\n"
                        f"{json.dumps(user_prompt_content, indent=2)}"
                    ),
                },
            ],
        )

        content = response.choices[0].message.content or "{}"
        parsed = json.loads(content)

        return self._parse_openai_response(parsed, state, latest_user_message=latest_user_message)

    def _build_dynamic_prompt(
        self,
        candidate_modules: list[CaseModule],
        mode: Mode,
    ) -> str:
        """Assemble universal instructions and schema."""
        prompt_parts = [INTAKE_BASE_SYSTEM_PROMPT]

        if candidate_modules:
            prompt_parts.append("\n### REFERENCE DOMAIN PERSPECTIVE (For Context Only):")
            for mod in candidate_modules:
                prompt_parts.append(
                    f"- **{mod.case_type}** ({mod.subcategory}): {mod.description}\n"
                    f"  Key Facts: {', '.join(mod.relevant_facts[:4])}"
                )

        prompt_parts.append(
            """
### Output JSON Schema:
Respond ONLY with a valid compact JSON object matching this structure:
{
  "jurisdiction": {
    "country": "India",
    "state": "string or null",
    "district": "string or null",
    "city": "string or null"
  },
  "case": {
    "domain": "string (employment | consumer | property | criminal | cybercrime | family | contract | government | general)",
    "issues": [
      {
        "issue": "string",
        "domain": "string",
        "status": "hypothesis | confirmed"
      }
    ],
    "summary": "string"
  },
  "financial": {
    "amount": float or null,
    "amount_raw": "string or null"
  },
  "extracted_facts": {
    "detected_domain": "string",
    "state": "string or null",
    "city": "string or null",
    "core_issue": "string or null",
    "amount": "string or null"
  },
  "is_ready_for_qa": boolean (true ONLY when all crucial dispute facts and location are established to render formal legal advice. Set false if you need more details or are asking clarifying questions),
  "is_new_legal_issue": boolean (true if the client introduces or shifts to a brand new legal dispute),
  "followup_question": "string or null (Use this whenever intake is ongoing or when you need clarifying details before rendering formal advice. Must keep is_ready_for_qa = false)",
  "direct_legal_answer": "string or null (Provide full actionable advice when is_ready_for_qa = true, or your empathetic, conversational response for ongoing follow-up questions / conceptual inquiries like 'What is a court')"
}
"""
        )
        return "\n".join(prompt_parts)

    # Multilingual keyword map used to tag which fact dimension a question asks about.
    # Questions are often stored in the client's language (Hindi / Telugu / ...), so
    # English-only keyword checks cannot tell that a question was already asked.
    _QUESTION_FACT_KEYWORDS: dict[str, tuple[str, ...]] = {
        "jurisdiction": (
            "which state", "state or city", "which city", "located in", "stationed",
            "where do you live", "where are you based",
            "राज्य", "शहर", "कहाँ", "कहां", "రాష్ట్ర", "నగర", "ఎక్కడ", "ఊరు",
            "மாநில", "நகர", "எங்கே", "ರಾಜ್ಯ", "ನಗರ", "ಎಲ್ಲಿ",
        ),
        "core_issue": (
            "what happened", "what is your problem", "what is the problem", "describe your problem",
            "tell me about your problem", "what issue are you facing",
            "समस्या क्या", "क्या हुआ", "क्या परेशानी", "क्या दिक्कत",
            "సమస్య ఏమిటి", "సమస్య ఏంటి", "ఏం జరిగింది", "ఏమి జరిగింది", "ఏమైంది",
            "என்ன பிரச்சனை", "என்ன நடந்தது", "ಏನು ಸಮಸ್ಯೆ", "ಏನಾಯಿತು",
        ),
        "employment_type": (
            "private company", "government/psu", "government department", "or psu",
            "निजी", "प्राइवेट", "सरकारी", "ప్రైవేట్", "ప్రభుత్వ", "தனியார்", "ಖಾಸಗಿ",
        ),
        "financial_dues": (
            "unpaid salary", "notice pay", "other dues", "dues owed", "pending salary",
            "approximate amount", "बकाया", "वेतन", "బకాయి", "జీతం", "நிலுவை", "ಬಾಕಿ",
        ),
        "written_contract": (
            "written employment contract", "offer letter", "appointment letter",
            "अनुबंध", "ऑफर लेटर", "नियुक्ति पत्र", "ఒప్పందం", "ఆఫర్ లెటర్", "நியமனக் கடிதம்", "ನೇಮಕಾತಿ ಪತ್ರ",
        ),
    }

    @classmethod
    def _infer_question_fact_keys(cls, question: str | None) -> set[str]:
        """Return canonical fact keys a (possibly non-English) question asks about."""
        if not question:
            return set()
        q = str(question).lower()
        return {key for key, words in cls._QUESTION_FACT_KEYWORDS.items() if any(w in q for w in words)}

    @staticmethod
    def _canonical_fact_key(fact_key: str) -> str:
        """Map module-specific fact keys onto the canonical keys used for asked-tracking."""
        k = (fact_key or "").lower()
        if "jurisdiction" in k:
            return "jurisdiction"
        if k in ("employment_type", "employer_type"):
            return "employment_type"
        if k in ("financial_dues", "amount", "salary"):
            return "financial_dues"
        if "contract" in k:
            return "written_contract"
        return k

    @staticmethod
    def _is_question_duplicate(q_text: str, prev_questions: list[str]) -> bool:
        if not q_text or not prev_questions:
            return False
        # Treat the Devanagari full stop (danda) like a period so the acknowledgement
        # preamble of Hindi questions is stripped the same way as in English.
        q_text = q_text.replace("।", ".")
        prev_questions = [p.replace("।", ".") for p in prev_questions]
        norm_q = q_text.strip().lower()
        if "*(why this matters:" in norm_q:
            norm_q = norm_q.split("*(why this matters:")[0].strip()
        if "?" in norm_q:
            norm_q = norm_q.split("?")[-2].split(".")[-1].strip()

        stop_words = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "have", "has", "had", "does", "would", "should", "could", "your", "you",
            "about", "please", "case", "state", "share", "tell", "this", "that", "there",
            "determine", "applicable", "framework", "regime", "claim", "under", "statutory",
            "city", "legal", "court", "authority", "forum", "details"
        }
        q_words = {
            re.sub(r"[^\w]", "", w)
            for w in norm_q.split()
            if len(w) > 3 and re.sub(r"[^\w]", "", w) not in stop_words
        }

        for prev in prev_questions:
            norm_prev = prev.strip().lower()
            if "*(why this matters:" in norm_prev:
                norm_prev = norm_prev.split("*(why this matters:")[0].strip()
            if norm_q in norm_prev or norm_prev in norm_q:
                return True
            if "?" in norm_prev:
                norm_prev = norm_prev.split("?")[-2].split(".")[-1].strip()
            prev_words = {
                re.sub(r"[^\w]", "", w)
                for w in norm_prev.split()
                if len(w) > 3 and re.sub(r"[^\w]", "", w) not in stop_words
            }
            shared = q_words & prev_words
            if len(shared) >= 3 or (q_words and len(shared) / len(q_words) >= 0.6):
                return True
        return False

    def _is_fact_already_asked(
        self,
        fact: MissingFact,
        prev_questions: list[str],
        user_text: str = "",
    ) -> bool:
        """Check if a missing fact dimension has already been queried or resolved in conversation."""
        key = fact.fact_key.lower()
        u_lower = user_text.lower() if user_text else ""

        # Negative checks: if user explicitly stated absence of notice, marriage, documents, etc.
        if any(w in key for w in ["notice", "demolition", "sealing"]):
            if any(w in u_lower for w in ["no notice", "haven't received any notice", "not received any notice", "didn't receive any notice", "no official notice", "no written communication", "no letter", "never received"]):
                return True
        if any(w in key for w in ["marriage", "spouse", "matrimonial", "divorce", "solemniz"]):
            if any(w in u_lower for w in ["not married", "unmarried", "single", "never married", "living with parents"]):
                return True
        if any(w in key for w in ["children", "child", "custody"]):
            if any(w in u_lower for w in ["no children", "no child", "no kids", "don't have children", "don't have any children"]):
                return True
        if any(w in key for w in ["document", "paper", "proof", "evidence"]):
            if any(w in u_lower for w in ["no document", "don't have document", "no proof", "no paper", "lost document"]):
                return True

        if not prev_questions:
            return False
        if self._is_question_duplicate(fact.sample_question, prev_questions):
            return True
        for prev in prev_questions:
            p = prev.lower()
            if key in ("employment_type", "employer_type") and any(w in p for w in ["private", "government", "psu", "organization"]):
                return True
            if "jurisdiction" in key and any(w in p for w in ["state", "city", "located", "stationed"]):
                return True
            if ("amount" in key or "dues" in key or "financial" in key) and any(w in p for w in ["dues", "salary", "unpaid", "amount", "gratuity"]):
                return True
            if "contract" in key and any(w in p for w in ["contract", "offer letter", "appointment letter", "agreement"]):
                return True
            if "possession" in key and any(w in p for w in ["locked out", "possession", "vacate"]):
                return True
            if any(w in key for w in ["notice", "communication"]) and any(w in p for w in ["notice", "communication", "letter"]):
                return True
        return False

    def _parse_openai_response(
        self,
        parsed: dict[str, Any],
        state: ConversationRecord,
        latest_user_message: str = "",
    ) -> IntakeAnalysisResult:
        """Parse structured output into UniversalCaseState."""
        raw_facts = parsed.get("extracted_facts") or {}
        extracted_facts = {k: v for k, v in raw_facts.items() if v is not None and v != ""}

        # Collect all user texts across turns
        user_msg_count = 0
        user_messages = []
        previous_questions_lower = []
        for m in state.messages:
            m_role = getattr(m, "role", None)
            if isinstance(m, dict):
                m_role = m.get("role")
            m_content = str(getattr(m, "content", "")) if hasattr(m, "content") else (str(m.get("content", "")) if isinstance(m, dict) else str(m))
            if m_role in (MessageRole.USER, "user"):
                user_msg_count += 1
                user_messages.append(m_content)
            elif m_role in (MessageRole.ASSISTANT, "assistant"):
                previous_questions_lower.append(m_content.strip().lower())
                # Also consider the original (usually English) wording so keyword-based
                # "already asked" checks work for regional-language conversations.
                m_original = getattr(m, "original_content", None) if not isinstance(m, dict) else m.get("original_content")
                if m_original and str(m_original).strip().lower() != m_content.strip().lower():
                    previous_questions_lower.append(str(m_original).strip().lower())

        # Fact dimensions the assistant has already asked about in this dispute (any language).
        chosen_fact_key: str | None = None
        asked_fact_keys: set[str] = set(state.facts.get("asked_fact_keys") or [])
        for prev_q in previous_questions_lower:
            # Only short question-style turns count (not long explanatory answers).
            if "?" in prev_q and len(prev_q) < 600:
                asked_fact_keys |= self._infer_question_fact_keys(prev_q)

        if latest_user_message and (not user_messages or latest_user_message != user_messages[-1]):
            user_messages.append(latest_user_message)
            user_msg_count += 1

        all_user_text = " ".join(user_messages)
        from conversation.followup import extract_facts
        deterministic_facts = extract_facts(all_user_text)
        for k, v in deterministic_facts.items():
            if k not in extracted_facts or not extracted_facts[k]:
                extracted_facts[k] = v

        # Build UniversalCaseState
        case_info = parsed.get("case") or {}
        existing_domain = state.facts.get("detected_domain") or (
            state.facts.get("case_state", {}).get("case_domain")
            if isinstance(state.facts.get("case_state"), dict)
            else None
        )
        parsed_domain = case_info.get("domain") or extracted_facts.get("detected_domain")
        domain = parsed_domain or existing_domain or "general"
        extracted_facts["detected_domain"] = domain

        # Detect if this is a newly introduced legal issue
        is_new_issue = bool(parsed.get("is_new_legal_issue"))
        if not is_new_issue and existing_domain and parsed_domain:
            if existing_domain != "general" and parsed_domain != "general" and existing_domain != parsed_domain:
                is_new_issue = True

        if is_new_issue:
            # Find the start of the new issue in user_messages
            start_idx = len(user_messages) - 1
            for idx, msg in enumerate(user_messages):
                if re.search(r"\b(another legal issue|different legal issue|new legal issue|separate issue|another matter|different matter)\b", msg, re.I):
                    start_idx = idx
                    break
            current_issue_messages = user_messages[start_idx:]
            all_user_text = " ".join(current_issue_messages)
            # Re-extract deterministic facts only for the new issue
            deterministic_facts = extract_facts(all_user_text)
            # Drop old domain-specific facts
            old_domain_keys = {"employment_type", "written_contract", "dues_period", "salary"}
            extracted_facts = {k: v for k, v in extracted_facts.items() if k not in old_domain_keys}
            # Questions asked for the previous dispute do not count for the new one
            asked_fact_keys = set()
            for k, v in deterministic_facts.items():
                if k not in extracted_facts or not extracted_facts[k]:
                    extracted_facts[k] = v

        jur_data = parsed.get("jurisdiction") or {}
        if extracted_facts.get("state") and not jur_data.get("state"):
            jur_data["state"] = extracted_facts["state"]
        if extracted_facts.get("city") and not jur_data.get("city"):
            jur_data["city"] = extracted_facts["city"]
        elif jur_data.get("state") and "state" not in extracted_facts:
            extracted_facts["state"] = jur_data["state"]

        # Enforce canonical city to state mapping (prevents LLM hallucinating Bengaluru -> West Bengal)
        from conversation.followup import MAJOR_INDIAN_CITIES, CANONICAL_CITY_NAMES
        city_candidate = jur_data.get("city") or extracted_facts.get("city")
        if city_candidate:
            norm_c = str(city_candidate).strip().lower()
            for c_k, s_v in MAJOR_INDIAN_CITIES.items():
                if norm_c == c_k.lower() or c_k.lower() in norm_c:
                    canon_c = CANONICAL_CITY_NAMES.get(c_k, c_k)
                    jur_data["city"] = canon_c
                    jur_data["state"] = s_v
                    extracted_facts["city"] = canon_c
                    extracted_facts["state"] = s_v
                    break

        raw_issues = case_info.get("issues", [])
        issues_list = []
        for i in raw_issues:
            if isinstance(i, dict):
                issues_list.append(
                    LegalIssue(
                        issue=i.get("issue", "Legal Dispute"),
                        domain=i.get("domain", domain),
                        status=i.get("status", "hypothesis"),
                        confidence=float(i.get("confidence", 0.7)),
                        applicable_laws=i.get("applicable_laws", []),
                    )
                )
            elif isinstance(i, str):
                issues_list.append(LegalIssue(issue=i, domain=domain))

        risk_data = parsed.get("risk") or {}
        urgency_val = parsed.get("urgency") or risk_data.get("level") or "normal"
        risk_obj = Risk(
            level=urgency_val,
            flags=risk_data.get("flags", []),
            reason=risk_data.get("reason"),
            recommended_emergency_action=risk_data.get("recommended_emergency_action"),
        )

        # Check case_classification for legacy & test compatibility
        cc = parsed.get("case_classification") or {}
        primary_category = cc.get("primary_category") or parsed.get("primary_category") or domain.title()
        subcategory = cc.get("subcategory") or parsed.get("subcategory")
        case_type = cc.get("specific_case_type") or cc.get("case_type") or parsed.get("case_type") or (issues_list[0].issue if issues_list else "Legal Inquiry")

        # Check parties format (dict vs list)
        raw_parties = parsed.get("parties", [])
        if isinstance(raw_parties, list):
            parties_val = [Party(**p) if isinstance(p, dict) and "name" in p else p for p in raw_parties]
        else:
            parties_val = raw_parties

        # Financial info
        raw_fin_info = parsed.get("financial_info") or {}
        fin_obj = Financial(**(parsed.get("financial") or {}))
        if isinstance(raw_fin_info, dict) and raw_fin_info.get("amount"):
            if not fin_obj.amount_raw:
                fin_obj.amount_raw = raw_fin_info["amount"]
        elif fin_obj.amount_raw:
            raw_fin_info["amount"] = fin_obj.amount_raw

        # Confidence (can be str or dict)
        confidence_val = cc.get("confidence") or parsed.get("confidence")
        if not confidence_val:
            confidence_val = ConfidenceScores()
        elif isinstance(confidence_val, dict):
            try:
                confidence_val = ConfidenceScores(**confidence_val)
            except Exception:
                pass

        # Build clean UniversalCaseState
        universal_state = UniversalCaseState(
            jurisdiction=Jurisdiction(
                country=jur_data.get("country", "India"),
                state=jur_data.get("state") or extracted_facts.get("state"),
                district=jur_data.get("district"),
                city=jur_data.get("city"),
            ),
            case_domain=domain,
            issues=issues_list,
            summary=case_info.get("summary"),
            financial=fin_obj,
            financial_info=raw_fin_info,
            dates=Dates(**(parsed.get("dates") or {})),
            parties=parties_val,
            evidence=[EvidenceItem(**e) for e in parsed.get("evidence", []) if isinstance(e, dict)],
            actions_already_taken=[ActionTaken(**a) for a in parsed.get("actions_already_taken", []) if isinstance(a, dict)],
            user_goal=parsed.get("user_goal"),
            risk=risk_obj,
            missing_facts=[MissingFact(**m) for m in parsed.get("missing_facts", []) if isinstance(m, dict)],
            confidence=confidence_val,
            known_facts=parsed.get("known_facts", []),
            primary_category=primary_category,
            subcategory=subcategory,
            case_type=case_type,
            urgency=urgency_val,
            possible_alternatives=cc.get("possible_alternatives", parsed.get("possible_alternatives", [])),
            related_case_types=cc.get("related_case_types", parsed.get("related_case_types", [])),
            missing_information=parsed.get("missing_information", []),
        )

        # Merge known deterministic facts into universal_state
        if domain == "employment":
            if extracted_facts.get("employment_type"):
                universal_state.domain_extensions.setdefault("employment", {})["employment_type"] = extracted_facts["employment_type"]
                universal_state.known_facts.append({"fact": f"employment_type: {extracted_facts['employment_type']}", "source": "user_statement"})
            if extracted_facts.get("written_contract"):
                universal_state.domain_extensions.setdefault("employment", {})["written_contract"] = extracted_facts["written_contract"]
                universal_state.known_facts.append({"fact": f"written_contract: {extracted_facts['written_contract']}", "source": "user_statement"})
        elif is_new_issue:
            universal_state.domain_extensions = {}
            universal_state.known_facts = []

        if extracted_facts.get("amount"):
            universal_state.financial.amount = extracted_facts["amount"]
        if extracted_facts.get("amount_raw"):
            universal_state.financial.amount_raw = extracted_facts["amount_raw"]
        if extracted_facts.get("dues_period"):
            universal_state.financial.dues_period = extracted_facts["dues_period"]
            universal_state.known_facts.append({"fact": f"dues_period: {extracted_facts['dues_period']}", "source": "user_statement"})

        is_ready = bool(parsed.get("is_ready_for_qa", False))
        followup = parsed.get("followup_question")
        synthesized_query = parsed.get("synthesized_query")

        # Mode & Turn Safety Enforcement
        is_duplicate = False
        if state.mode in (Mode.READABLE, Mode.INFORMATIVE):
            is_ready = True
        elif state.mode == Mode.ACTIONABLE:
            latest_msg = user_messages[-1].lower() if user_messages else ""

            user_demanded_advice = any(
                phrase in latest_msg
                for phrase in [
                    "skip question", "tell me what to do", "give me advice now",
                    "no more question", "just advise", "remedy now", "legal advice now",
                    "what should i do", "what are my options"
                ]
            )

            # Detect if the client asked whether their state/location matters
            user_asked_state_relevance = bool(
                re.search(
                    r"\b(does\s+it\s+not\s*matter|does\s+(the\s+)?state\s+matter|matter\s+which\s+state|why\s+(does\s+)?state\s+matter|does\s+it\s+matter\s+where|which\s+state\s+i\s+am\s+in)\b",
                    latest_msg,
                    re.I,
                )
            )

            has_jurisdiction = bool(
                universal_state.jurisdiction.state
                or universal_state.jurisdiction.city
                or extracted_facts.get("state")
                or extracted_facts.get("city")
            )

            tech_corporate_keywords = [
                "private company", "private firm", "private tech", "private sector", "startup", "mnc", "corporate",
                "tech firm", "it company", "government", "govt", "psu", "civil servant", "public sector",
                "google", "microsoft", "amazon", "apple", "meta", "infosys", "tcs", "wipro", "accenture",
                "cognizant", "ibm", "deloitte", "flipkart", "swiggy", "zomato", "uber", "ola", "pvt ltd", "pvt"
            ]
            has_employment_type = bool(
                extracted_facts.get("employment_type")
                or (isinstance(universal_state.domain_extensions, dict) and universal_state.domain_extensions.get("employment", {}).get("employment_type"))
                or any(kw in all_user_text.lower() for kw in tech_corporate_keywords)
            )
            if domain == "employment" and not extracted_facts.get("employment_type") and any(
                kw in all_user_text.lower() for kw in [
                    "google", "microsoft", "amazon", "apple", "meta", "infosys", "tcs", "wipro",
                    "accenture", "cognizant", "ibm", "deloitte", "flipkart", "swiggy", "zomato",
                    "uber", "ola", "startup", "mnc", "corporate", "private", "tech firm", "it company"
                ]
            ):
                extracted_facts["employment_type"] = "private"
                universal_state.domain_extensions.setdefault("employment", {})["employment_type"] = "private"
                universal_state.known_facts.append({"fact": "employment_type: private", "source": "user_statement"})
                has_employment_type = True

            # Re-evaluate missing facts with updated universal_state and user messages
            missing_after = self._fallback_engine.evaluate_missing_facts(universal_state, user_messages_text=all_user_text)
            high_priority_missing = [m for m in missing_after if m.legal_importance == "HIGH"]

            is_duplicate = False
            if followup:
                is_duplicate = self._is_question_duplicate(followup, previous_questions_lower)
                # Regional-language chats: if the model re-asks only things it has already
                # asked (e.g. "what is your problem?", "where do you live?"), do not repeat it.
                if not is_duplicate and (state.language or "en") != "en":
                    followup_keys = self._infer_question_fact_keys(followup)
                    if followup_keys and followup_keys <= asked_fact_keys:
                        is_duplicate = True

            # Build unasked list: high priority facts for this domain that have not yet been queried or resolved
            unasked: list[MissingFact] = [
                m for m in high_priority_missing
                if not self._is_fact_already_asked(m, previous_questions_lower, user_text=all_user_text)
                and self._canonical_fact_key(m.fact_key) not in asked_fact_keys
            ]

            # PROGRAMMATIC READINESS & ADVOCATE JURISDICTION GATE:
            # Note: If this is a newly introduced legal issue, advice has NOT been given for it yet!
            has_given_advice = bool((state.legal_qa_results or getattr(state, "stage", None) == "answered") and not is_new_issue)

            if has_given_advice:
                conversational_reply = parsed.get("direct_legal_answer") or parsed.get("followup_question") or followup
                if conversational_reply:
                    is_ready = True
                    followup = None
                elif followup and not is_duplicate:
                    is_ready = False
                else:
                    is_ready = True
                    followup = None
            elif user_asked_state_relevance:
                is_ready = False
                followup = (
                    "Yes, territorial jurisdiction matters critically under Indian law. The exact legal forum, court bench, and statutory authority where your petition or claim must be filed—such as the jurisdictional bench of the Central Administrative Tribunal (CAT), State Administrative Tribunal, High Court under Article 226, or the local Labour Court/Authority—depends strictly on the State and City where you were posted or employed. Which State and City were you employed or stationed in?"
                )
                synthesized_query = None
            elif user_demanded_advice:
                is_ready = True
                followup = None
            elif followup and not is_duplicate and not parsed.get("is_ready_for_qa"):
                # LLM asked a valid, non-duplicate conversational follow-up question — respect it!
                is_ready = False
            elif parsed.get("is_ready_for_qa"):
                # LLM determined intake is sufficient. Check required domain-specific schema gates:
                # In English, location answers are parsed reliably, so re-asking only happens when the
                # client genuinely dodged. In regional-language (voice) chats the answer often cannot be
                # parsed deterministically, so the jurisdiction question is asked at most once.
                jurisdiction_already_asked = (
                    "jurisdiction" in asked_fact_keys and (state.language or "en") != "en"
                )
                if state.mode == Mode.ACTIONABLE and not has_jurisdiction and not jurisdiction_already_asked:
                    is_ready = False
                    chosen_fact_key = "jurisdiction"
                    domain_def = domain_registry.get(universal_state.case_domain)
                    followup = domain_def.get_jurisdiction_question() if domain_def else "To identify the correct legal forum and applicable state acts, could you please confirm which State or City you are located in?"
                    synthesized_query = None
                elif (
                    universal_state.case_domain == "employment"
                    and user_msg_count <= 3
                    and not any(w in all_user_text.lower() for w in [
                        "salary", "dues", "pay", "lakh", "crore", "thousand", "rs", "₹", "gratuity",
                        "wage", "compensation", "death", "injury", "stroke", "selection", "interview",
                        "severance", "पेंडिंग", "वेतन", "रुपये", "बकाया", "पैसे", "pending"
                    ])
                    and not universal_state.financial.amount
                    and not universal_state.financial.amount_raw
                    and not universal_state.financial.dues_period
                    and any(m.fact_key in ("financial_dues", "amount", "salary") for m in unasked)
                ):
                    is_ready = False
                    top_due = next(m for m in unasked if m.fact_key in ("financial_dues", "amount", "salary"))
                    followup = top_due.sample_question
                    chosen_fact_key = top_due.fact_key
                    synthesized_query = None
                elif (
                    universal_state.case_domain == "employment"
                    and not has_employment_type
                    and "employment_type" not in asked_fact_keys
                ):
                    is_ready = False
                    chosen_fact_key = "employment_type"
                    followup = "Were you working for a private company, or was this a government department or PSU?"
                    synthesized_query = None
                elif (
                    universal_state.case_domain == "cybercrime"
                    and not (universal_state.financial.amount or universal_state.financial.amount_raw)
                    and not any(a.action in ["police_complaint_filed", "bank_or_cyber_notified"] for a in universal_state.actions_already_taken)
                    and unasked
                ):
                    is_ready = False
                    followup = unasked[0].sample_question
                    chosen_fact_key = unasked[0].fact_key
                    synthesized_query = None
                else:
                    is_ready = True
                    followup = None
            elif unasked and not user_demanded_advice:
                # Fallback only when LLM did not provide a follow-up and did not declare ready
                is_ready = False
                top_missing = unasked[0]
                followup = top_missing.sample_question
                chosen_fact_key = top_missing.fact_key
                synthesized_query = None
            else:
                is_ready = True
                followup = None

        # If this is a new dispute and the response is asking clarifying questions / details,
        # it is an intake follow-up turn — NOT ready for final QA yet!
        candidate_followup = parsed.get("followup_question")
        raw_answer = str(parsed.get("direct_legal_answer") or "").strip()
        is_reply_a_question = bool(
            candidate_followup
            or raw_answer.endswith("?")
            or any(phrase in raw_answer.lower() for phrase in [
                "can you share", "was there any notice", "did you receive", "what reason was given",
                "please share more details", "could you clarify", "could you please confirm",
                "were you given", "why were you forced"
            ])
        )
        if is_new_issue and is_reply_a_question and not is_duplicate:
            is_ready = False
            followup = candidate_followup or raw_answer
            direct_legal_answer = None

        if is_ready:
            followup = None
            jurisdiction_str = universal_state.jurisdiction.state or extracted_facts.get("state") or "India"
            city_str = universal_state.jurisdiction.city or extracted_facts.get("city") or ""
            loc_full = f"{city_str}, {jurisdiction_str}".strip(", ")
            core_issue = universal_state.case_type or extracted_facts.get("core_issue") or (universal_state.issues[0].issue if universal_state.issues else "legal dispute")
            raw_amt = universal_state.financial.amount
            formatted_amt = f"₹{raw_amt:,.0f}" if isinstance(raw_amt, (int, float)) else str(raw_amt or "")
            dues_str = universal_state.financial.amount_raw or (formatted_amt if formatted_amt else universal_state.financial.dues_period) or ""

            # Anchor query strictly to active dispute, never old resolved cases
            anchor_idx = 0
            if is_new_issue:
                anchor_idx = start_idx
            elif state.facts.get("active_case_anchor_idx") is not None:
                anchor_idx = int(state.facts.get("active_case_anchor_idx", 0))

            if anchor_idx >= len(user_messages) or anchor_idx < 0:
                anchor_idx = 0

            active_user_messages = user_messages[anchor_idx:]
            initial_statement = active_user_messages[0] if active_user_messages else ""

            domain_def = domain_registry.get(universal_state.case_domain)

            # Check if government employee
            is_govt_emp = False
            ext_emp = universal_state.domain_extensions.get("employment", {}) if isinstance(universal_state.domain_extensions, dict) else {}
            if isinstance(ext_emp, dict) and ext_emp.get("employment_type") == "government":
                is_govt_emp = True
            elif any("government" in str(f).lower() for f in universal_state.known_facts):
                is_govt_emp = True

            fact_bullets = [
                f"  - Jurisdiction: {loc_full}",
                f"  - Core Issue: {core_issue}",
            ]
            if dues_str:
                fact_bullets.append(f"  - Monetary Quantum / Dues: {dues_str}")
            if is_govt_emp:
                fact_bullets.append("  - Employment Sector: Government Civil Servant / Public Post")
                fact_bullets.append("  - Required Documentation & Strategy: Appointment order, written dismissal/inquiry order, and pay slips. If withheld, enforce requisition under Section 6 RTI Act 2005 and secondary proof via Bank salary credits under Section 114 Evidence Act / Section 119 BSA 2023.")
                fact_bullets.append("  - Forum Jurisdiction: Central Administrative Tribunal (CAT) / State Administrative Tribunal under Administrative Tribunals Act 1985 Section 19 or High Court under Article 226.")

            for k, v in extracted_facts.items():
                if k not in {"state", "city", "core_issue", "detected_domain", "amount", "amount_raw", "dues_period", "employment_type", "active_case_anchor_idx"}:
                    fact_bullets.append(f"  - {k.replace('_', ' ').title()}: {v}")

            facts_block = "\n".join(fact_bullets)
            if not synthesized_query or len(synthesized_query.strip()) < 120 or (is_govt_emp and "Tribunal" not in synthesized_query):
                if is_govt_emp:
                    statute_focus = "Administrative Tribunals Act 1985 (Section 19), Article 311 & Article 226 of the Constitution of India, and Payment of Wages / Gratuity provisions"
                elif domain_def and domain_def.primary_statutes:
                    statute_focus = ", ".join(domain_def.primary_statutes[:3])
                else:
                    statute_focus = "relevant Indian statutory provisions and judicial forums"

                later_user_msgs = [m for m in active_user_messages[1:] if m.strip() and m.strip().lower() not in ("yes", "no", "ok", "okay", "thanks", "thank you")]
                later_context_block = ""
                if later_user_msgs:
                    later_context_block = "\n\nAdditional client updates & follow-up statements:\n" + "\n".join(f"  - {m}" for m in later_user_msgs)

                synthesized_query = (
                    f"Client's legal concern: {initial_statement}\n\n"
                    f"Relevant details established:\n"
                    f"{facts_block}\n\n"
                    f"Spotted legal issues:\n"
                    f"  - {core_issue}"
                    f"{later_context_block}\n\n"
                    f"Address the recipient directly as 'you' in second person. What direct actionable "
                    f"legal remedies, filing procedures, evidentiary fallback strategies, and {statute_focus} apply?"
                )

        if has_given_advice:
            direct_legal_answer = parsed.get("direct_legal_answer") or parsed.get("followup_question") or followup
            if direct_legal_answer:
                followup = None
                is_ready = True
        else:
            direct_legal_answer = parsed.get("direct_legal_answer")

        active_lang = state.language or "en"
        from services.language import is_indic_language, localize_system_question
        if followup and is_indic_language(active_lang):
            followup = localize_system_question(followup, active_lang)

        # Remember which fact dimensions have now been asked so the same question is
        # never asked again in this dispute, even if the answer (e.g. in Hindi voice)
        # could not be parsed deterministically.
        if followup and not is_ready:
            asked_fact_keys |= self._infer_question_fact_keys(followup)
            if chosen_fact_key:
                asked_fact_keys.add(self._canonical_fact_key(chosen_fact_key))
        state.facts["asked_fact_keys"] = sorted(asked_fact_keys)

        return IntakeAnalysisResult(
            extracted_facts=extracted_facts,
            is_ready_for_qa=is_ready,
            followup_question=followup,
            synthesized_query=synthesized_query,
            case_state=universal_state.model_dump(),
            direct_legal_answer=direct_legal_answer,
            is_new_legal_issue=is_new_issue,
        )

    # Backward compatibility alias
    _analyze_with_fallback = _fallback_analyze
