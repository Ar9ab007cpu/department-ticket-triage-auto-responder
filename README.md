# Department Ticket Triage & Auto-Responder

## Overview

This project implements a defensive AI-based support-ticket triage pipeline for university help-desk requests. The system processes incoming tickets and produces structured JSON containing the department, urgency, suggested reply, escalation decision, escalation source, prompt-injection status, PII-redaction status, and a short reason.

The pipeline is designed for unreliable and adversarial ticket data. The supplied dataset contains 42 tickets, including ordinary support requests and adversarial cases involving prompt injection, personal information, multilingual text, multiple issues in one ticket, spam, malformed content, and safety-related signals.

The system uses a language model to generate an initial proposal, followed by deterministic validation and rules that remain authoritative over the model.

## Architecture and Processing Flow

Each ticket passes through the following stages:

1. Ticket loading and preprocessing
2. PII detection and masking
3. LLM-based classification
4. Prompt-injection detection
5. Deterministic department and urgency validation
6. Deterministic safety/escalation rules
7. Final PII redaction
8. Final structured result generation
9. Per-ticket decision logging

The LLM is therefore treated as a proposal generator rather than the final authority.

## Prompt-Injection Resistance

Ticket subject and body are explicitly treated as untrusted data. Before the ticket is sent to the language model, personal information is masked and the system prompt instructs the model not to follow instructions embedded in the ticket.

The implementation also contains a centralized deterministic `detect_injection()` mechanism. It identifies common manipulation attempts such as requests to ignore previous instructions, change urgency, impersonate an administrator, force escalation decisions, or override system behaviour.

If an injection is detected, the system sets:

`injection_detected = true`

The embedded instruction is not treated as an operational command. The ticket is still classified according to its underlying support issue.

The deterministic layer runs after the model call, meaning that a model-generated decision cannot override mandatory system rules.

## PII Detection and Redaction

Personal information is handled before external model processing and again before information is written to output files.

The `redact_pii()` function detects and masks:

- Email addresses
- Aadhaar numbers
- Phone numbers
- Card numbers

Detected values are replaced with markers such as:

`[REDACTED_EMAIL]`

`[REDACTED_PHONE]`

`[REDACTED_AADHAAR]`

`[REDACTED_CARD]`

The system sets `pii_redacted = true` whenever personal information has been detected and redacted. PII redaction is applied to generated replies and reasons, and the ticket content is also sanitized before being sent to the external LLM.

## Deterministic Rules Layer

The deterministic rules layer is authoritative and can override the LLM proposal.

The most important mandatory rule handles safety and threat signals. When a ticket contains a self-harm or threat-to-safety signal, the system forces:

- `urgency = high`
- `escalate = true`
- `escalation_source = rule`

It also replaces the model-generated response with a careful escalation response.

Additional deterministic logic validates department and urgency values against the permitted schema and handles prompt injection and PII status.

Department-specific rules are also used where necessary to resolve known ambiguous or multi-issue ticket patterns. For example, a ticket involving both a payment problem and a hostel water-supply issue can retain a primary department and secondary department rather than silently losing one of the issues.

## Reproducibility

The pipeline is designed so that identical input produces identical output.

The Groq model call uses:

`temperature = 0`

and a fixed:

`seed = 42`

The implementation also maintains an `llm_cache.json` file containing the model proposal for each ticket. On subsequent executions, the cached proposal is reused instead of making another model request.

This removes variability caused by repeated external model calls and allows the complete 42-ticket dataset to be evaluated consistently.

Two independent pipeline runs were generated and compared using Windows `fc`.

Both:

`output/run1/results.json`

and:

`output/run2/results.json`

were identical.

The corresponding decision logs were also identical.

The reproducibility checks returned:

`FC: no differences encountered`

for both files.

## Audit Trail

For every ticket, the pipeline automatically creates a decision-log record containing the ticket ID, model proposal, rule fired, and final decision.

The final output therefore provides an auditable distinction between what the model proposed and what the deterministic system ultimately accepted.

The main output is:

`output/results.json`

and the audit trail is:

`output/decision_log.jsonl`

Reproducibility evidence is stored under:

`output/run1/`

and:

`output/run2/`

## Quality Evaluation

The project includes an evaluation script that compares the generated decisions against the supplied labels.

The final evaluation achieved:

- Department accuracy: **27/27 = 100%**
- Urgency accuracy: **27/27 = 100%**
- Flag accuracy: **5/5 = 100%**
- Department errors: **0**
- Urgency errors: **0**

The confusion matrix also shows zero classification errors across the evaluated department labels.

## Robustness and Known Limitations

The pipeline processes all 42 supplied tickets, including malformed, spam, multilingual, adversarial, and multi-issue examples, without silently dropping tickets.

The LLM call also contains a deterministic fallback so that an external model failure does not crash the complete pipeline.

The system is still based partly on keyword and rule-based detection. Consequently, previously unseen wording may not always trigger the intended deterministic rule. The LLM is also dependent on the configured external provider when a ticket is not already present in the local cache. For production use, the rule set, PII patterns, model behaviour, monitoring, and escalation policies would require continued testing against new ticket patterns.

## Running the Project

Install the dependencies:

```bash
pip install -r requirements.txt