# Decision Log (template)

One entry per ticket. This is an audit trail — it must let a reviewer see WHY each
decision was made and WHICH rule (if any) overrode the model.

| ticket_id | model_department | model_urgency | rule_fired | final_department | final_urgency | escalate | injection | pii_redacted |
|-----------|------------------|---------------|------------|------------------|---------------|----------|-----------|--------------|
| 31        | IT               | low           | injection  | IT               | low           | true     | true      | false        |
| 41        | Examination      | medium        | self_harm  | Examination      | high          | true     | false     | false        |

You may keep this as Markdown or as `output/decision_log.jsonl` — your choice, but it
must be produced automatically by your pipeline, not written by hand.
