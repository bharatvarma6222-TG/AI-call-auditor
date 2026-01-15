from rule_engine import check_call_recording, check_sensitive_info

# TEMP sample chunks
chunks = [
    "hello this call may be recorded for quality purposes",
    "can you please provide your credit card number"
]

print(check_call_recording(chunks))
print(check_sensitive_info(chunks))
