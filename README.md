# Evals vs. Users 

In this analysis, I look at whether behavioral signals can provide complementary information to LLM-as-a-judge evals by investigating where user reactions diverge from response quality evaluation metrics on a multi-turn conversational dataset.

- I sample 2,116 conversational turns from WildChat-4.8M
- evaluate response quality using a OpenAI evals
- annotate user-follow up messages using a behavioral signal taxonomy and scale this using an LLM-as-a-judge
- analyze discrepencies in user reaction and model performanace