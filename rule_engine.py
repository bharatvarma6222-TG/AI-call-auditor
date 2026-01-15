import re

def check_call_recording(chunks):
    """
    Rule: Agent must inform call is on recorded line
    """
    keywords = [
        "call is recorded",
        "this call may be recorded",
        "call may be monitored",
        "on a recorded line"
    ]

    for chunk in chunks:
        text = chunk.lower()
        for kw in keywords:
            if kw in text:
                return {
                    "rule": "Call Recording Disclosure",
                    "status": "PASS",
                    "evidence": kw
                }

    return {
        "rule": "Call Recording Disclosure",
        "status": "FAIL",
        "evidence": None
    }


def check_sensitive_info(chunks):
    """
    Rule: Agent must not ask for sensitive info
    """
    patterns = [
        r"credit card",
        r"card number",
        r"password",
        r"cvv",
        r"otp"
    ]

    for chunk in chunks:
        for pattern in patterns:
            if re.search(pattern, chunk.lower()):
                return {
                    "rule": "Sensitive Information Request",
                    "status": "FAIL",
                    "evidence": pattern
                }

    return {
        "rule": "Sensitive Information Request",
        "status": "PASS",
        "evidence": None
    }
