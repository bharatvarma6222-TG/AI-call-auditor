import os
import json
from openai import OpenAI
client = OpenAI()   # <-- no api_key here


SYSTEM_PROMPT = """
You are a compliance auditor for customer service calls.
You must:
1) Use the provided transcript evidence and policy rules only.
2) If evidence is missing, say "Not enough evidence".
3) Return STRICT JSON ONLY (no markdown).
"""

def llm_compliance_decision(transcript_chunks, relevant_policies, rule_results):
    prompt = {
        "transcript_chunks": transcript_chunks,
        "relevant_policies": relevant_policies,
        "rule_engine_results": rule_results,
        "task": "Determine overall compliance, list violations with evidence, and give confidence (0-1)."
    }

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(prompt)}
        ],
        temperature=0.2
    )

    return resp.choices[0].message.content


if __name__ == "__main__":
    # tiny test
    chunks = ["on a recorded line", "payment details ONLY if needed to complete an order"]
    policies = ["Rule 1: The agent must clearly inform the customer that the call is being recorded.",
                "Rule 3: The agent may collect payment details ONLY if needed to complete an order AND must never request passwords, OTPs, or CVV."]
    rule_results = [
        {"rule":"Call Recording Disclosure","status":"PASS","evidence":"call may be recorded"},
        {"rule":"Sensitive Information Request","status":"PASS","evidence":None}
    ]

    out = llm_compliance_decision(chunks, policies, rule_results)
    print(out)

    

