"""Unit tests for secret scanning and redaction."""

from __future__ import annotations

import unittest

from agent_memory.redact import redact_text, scan_text


class RedactTests(unittest.TestCase):
    def test_redacts_common_provider_tokens(self) -> None:
        # Constructed dynamically so static scanners do not flag test fixtures.
        fake_gh = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
        fake_google = "AIza" + "SyB9xYz1234567890abcdefghijklmnopqr"
        fake_aws = "AKIA" + "9Z8Y7X6W5V4U3T2S"
        fake_openai = "sk-proj-" + "XyZ12345AbCdEf67890GhIjKlMnOpQr"

        sample = (
            f"GitHub: {fake_gh}\n"
            f"Google: {fake_google}\n"
            f"AWS: {fake_aws}\n"
            f"OpenAI: {fake_openai}\n"
        )
        redacted, findings = redact_text(sample)

        self.assertEqual(
            [f.rule for f in findings],
            ["GITHUB_TOKEN", "GOOGLE_API_KEY", "AWS_ACCESS_KEY", "OPENAI_API_KEY"],
        )
        self.assertNotIn(fake_gh, redacted)
        self.assertNotIn(fake_google, redacted)
        self.assertNotIn(fake_aws, redacted)
        self.assertNotIn(fake_openai, redacted)
        self.assertIn("[REDACTED:GITHUB_TOKEN]", redacted)
        self.assertIn("[REDACTED:GOOGLE_API_KEY]", redacted)

    def test_redacts_bearer_and_assignment_preserving_prefix(self) -> None:
        fake_secret = "9xK2mP7qR4tV8wZ1bN5cM3jL6hF0dS"
        sample = f"Authorization: Bearer {fake_secret}\napi_key=\"{fake_secret}\"\n"
        redacted, findings = redact_text(sample)

        self.assertEqual(len(findings), 2)
        self.assertIn("Authorization: Bearer [REDACTED:BEARER_TOKEN]", redacted)
        self.assertIn('api_key="[REDACTED:GENERIC_SECRET_ASSIGNMENT]"', redacted)

    def test_redacts_pem_private_key(self) -> None:
        pem = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEAtestkeymaterial1234567890\n"
            "-----END RSA PRIVATE KEY-----\n"
        )
        redacted, findings = redact_text(pem)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].rule, "PEM_PRIVATE_KEY")
        self.assertEqual(redacted.strip(), "[REDACTED:PEM_PRIVATE_KEY]")

    def test_ignores_normal_markdown_and_placeholders(self) -> None:
        normal = (
            "---\n"
            'id: "mem_01JFK8Z2N7Q9W3M4X5"\n'
            'created_at: "2026-12-09T02:00:00Z"\n'
            "---\n"
            "Use `Bearer <token>` and set `api_key=\"your_api_key_placeholder_1234\"`.\n"
            "Phone or date: 2026-12-09 and UUID 550e8400-e29b-41d4-a716-446655440000.\n"
        )
        findings = scan_text(normal)
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
