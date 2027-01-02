## Sources identiques (questions documents)

| mode | n | seconds | wait_seconds | llm_calls | input_tokens | output_tokens | keyword_score | language_ok | refusal_ok |
|---|---|---|---|---|---|---|---|---|---|
| rag | 6 | 9.14 | 0.00 | 1.00 | 2720.17 | 309.83 | 0.88 | 1.00 | 0.83 |
| agent_docs | 6 | 38.12 | 0.00 | 3.67 | 8709.83 | 920.67 | 0.78 | 0.83 | 1.00 |
| agent_full | 5 | 56.32 | 2.08 | 3.80 | 10943.60 | 907.60 | 0.85 | 1.00 | 1.00 |

## Questions agentiques (mémoire, SQL, Web, garde-fous)

| mode | n | seconds | wait_seconds | llm_calls | input_tokens | output_tokens | keyword_score | language_ok | refusal_ok |
|---|---|---|---|---|---|---|---|---|---|
| rag | 9 | 11.79 | 1.26 | 1.00 | 2572.00 | 411.11 | 0.21 | 1.00 | 0.56 |
| agent_docs | 9 | 55.29 | 1.23 | 4.22 | 12280.22 | 1249.78 | 0.50 | 0.89 | 0.89 |
| agent_full | 9 | 38.91 | 0.00 | 3.56 | 9335.00 | 908.11 | 1.00 | 1.00 | 1.00 |
