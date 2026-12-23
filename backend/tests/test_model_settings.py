"""All model and credential I/O is mocked. Do not access the user's key or provider."""
import os
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx

import llm
from answer_settings import router as answer_settings_router
import model_settings as settings


class SettingsTests(TestCase):
    def setUp(self):
        self.enterContext(patch("llm._runtime", {}))
        for name, initial in (("_direct", False), ("_last_check", ""), ("_last_generation", "")):
            self.enterContext(patch.object(settings, name, initial))
        for p in (patch.dict(os.environ, {}, clear=True), patch("llm._cached_specs", None),
                  patch("llm.DEFAULT_DEEPSEEK_MODEL", "deepseek-flash"), patch("llm._ollama_specs", return_value=[])):
            p.start()
            self.addCleanup(p.stop)
        self.vault = Mock(CRED_TYPE_GENERIC=1, CRED_PERSIST_LOCAL_MACHINE=2)
        self.vault.CredRead.side_effect = OSError("no saved key")
        vault = patch("model_settings.win32cred", self.vault)
        vault.start()
        self.addCleanup(vault.stop)
        remote = patch("model_settings.httpx.get", return_value=httpx.Response(200, json={"data": [{"id": "deepseek-flash"}]}))
        self.remote = remote.start()
        self.addCleanup(remote.stop)
        app = FastAPI()
        app.include_router(answer_settings_router)
        app.include_router(settings.create_settings_router(llm.configure_deepseek))
        self.client = TestClient(app, base_url="http://127.0.0.1:8001")
        self.addCleanup(self.client.close)
        self.local = patch("model_settings.LOOPBACK", {"localhost", "127.0.0.1", "testclient"})
        self.local.start()
        self.addCleanup(self.local.stop)
        self.path = "/api/models/deepseek"
        self.headers = {"Origin": "http://localhost:5173", "X-NexusMind-Settings": "1"}
        self.body = {"key": "dummy-local-test-key", "remember": False}

    def test_deepseek_is_visible_before_setup_and_accepts_an_account_model(self):
        options = llm.available_models()
        self.assertEqual(options[0]["provider"], "deepseek")
        self.assertFalse(options[0]["configured"])
        self.assertIsNone(llm.resolve_model(options[0]["id"]))
        self.remote.return_value = httpx.Response(200, json={"data": [{"id": "other-model"}]})
        self.client.post(self.path, headers=self.headers, json={**self.body, "model": "other-model"}).raise_for_status()
        self.assertEqual(llm.resolve_model("deepseek-flash").model, "other-model")
        self.assertIsNone(llm.resolve_model("ollama:local"))
        self.assertIsNone(llm.resolve_model("missing"))

    def test_answer_settings_are_local_and_secrets_are_scoped(self):
        path = "/api/models/answer"
        body = {**self.body, "provider": "qwen", "model": "new-model", "base_url": "https://example.test"}
        self.assertEqual(self.client.post(path, json=body).status_code, 403)
        self.remote.assert_not_called()
        self.remote.return_value = httpx.Response(200, json={"data": [{"id": "new-model"}]})
        for service, host in [("qwen", "dashscope.aliyuncs.com"), ("openai", "api.openai.com"),
                              ("moonshot", "api.moonshot.cn"), ("custom", "example.test")]:
            result = self.client.post(path, headers=self.headers, json={**body, "provider": service})
            result.raise_for_status()
            spec = llm.resolve_model(result.json()["id"])
            self.assertEqual(spec.provider, service)
            self.assertTrue(self.remote.call_args.args[0].startswith("https://" + host + "/"))
            self.assertFalse(self.remote.call_args.kwargs["follow_redirects"])
            self.assertNotIn(body["key"], result.text + repr(spec) + str(llm.available_models()))
        self.remote.return_value = httpx.Response(401, text=body["key"])
        error = self.client.post(path, headers=self.headers, json={**body, "key": "changed-key"})
        self.assertEqual(error.status_code, 401)
        self.assertNotIn(body["key"], error.text)
        self.assertEqual(llm.resolve_model("qwen:new-model").api_key, body["key"])
        self.assertFalse(os.getenv("DEEPSEEK_API_KEY"))

    def test_custom_and_ollama(self):
        path = "/api/models/answer"
        body = {**self.body, "provider": "custom", "model": "org/model"}
        for url in ["http://example.test", "https://example.test/v1?key=secret",
                    "https://example.test/v1/chat/completions", "https://user@example.test"]:
            self.assertEqual(self.client.post(path, headers=self.headers, json={**body, "base_url": url}).status_code, 422)
        self.client.post(path, headers=self.headers, json={**body, "base_url": "https://example.test/v1",
                                                          "skip_list": True}).raise_for_status()
        self.remote.assert_not_called()
        self.remote.return_value = httpx.Response(200, json={"models": [{"name": "llama:latest"}]})
        result = self.client.post(path, headers=self.headers, json={"provider": "ollama", "model": "llama"})
        self.assertEqual(result.json()["id"], "ollama:llama")
        self.assertEqual(self.remote.call_args.kwargs["headers"], {})

    def test_probe_is_explicit_and_uses_only_fixed_content(self):
        with patch("model_settings.OpenAI") as constructor, patch("model_completion.complete") as complete:
            path = self.path + "/probe"
            self.assertEqual(self.client.post(path).status_code, 403)
            self.assertEqual(self.client.post(path, headers=self.headers).status_code, 503)
            self.client.post(self.path, json=self.body, headers=self.headers).raise_for_status()
            complete.assert_not_called()
            complete.return_value = '{"ok":true}'
            response = self.client.post(path, json={"text": "private-doc"}, headers=self.headers)
            self.assertEqual(response.json(), {"ok": True})
            self.assertEqual(complete.call_count, 1)
            self.assertTrue(complete.call_args.kwargs["structured"])
            self.assertNotIn("private-doc", str(complete.call_args.args[2]))
            self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)
            complete.return_value = 'invalid-private-response'
            error = self.client.post(path, headers=self.headers)
            self.assertEqual(error.status_code, 502)
            self.assertNotIn("invalid-private-response", error.text)

    def test_ephemeral_activation_rotation_and_removal(self):
        self.assertFalse(llm.all_specs())
        for value in ["dummy-fixture-A", "dummy-fixture-B"]:
            r = self.client.post(self.path, headers=self.headers, json={"key": value})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(llm.all_specs()[0].api_key, value)
            self.assertNotIn(value, r.text + self.client.get(self.path).text + str(llm.available_models()))
        self.vault.CredWrite.assert_not_called()
        self.assertEqual(self.remote.call_args.args[0], "https://api.deepseek.com/models")
        self.assertFalse(self.remote.call_args.kwargs["follow_redirects"])
        self.assertEqual(self.client.delete(self.path, headers=self.headers).status_code, 200)
        self.assertFalse(llm.all_specs())

    def test_vault_write_error_preserves_active_key(self):
        os.environ["DEEPSEEK_API_KEY"] = "existing-test-key"
        self.vault.CredWrite.side_effect = TypeError("invalid credential type")
        response = self.client.post(self.path, headers=self.headers, json={**self.body, "remember": True})
        self.assertEqual(response.status_code, 503)
        self.assertIn("凭据保存失败", response.json()["detail"])
        self.assertNotIn(self.body["key"], response.text)
        self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "existing-test-key")

    def test_vault_requires_opt_in_and_only_loads_for_official_host(self):
        self.remote.return_value = httpx.Response(200, json={"data": [{"id": "deepseek-v4-flash"}]})
        r = self.client.post(self.path, headers=self.headers, json={**self.body, "remember": True})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(llm.all_specs()[0].model, "deepseek-v4-flash")
        self.vault.CredWrite.assert_called_once()
        self.vault.CredRead.side_effect = None
        written = self.vault.CredWrite.call_args.args[0]["CredentialBlob"]
        self.assertEqual(written, self.body["key"])
        self.vault.CredRead.return_value = {"CredentialBlob": written.encode("utf-16-le")}
        self.assertEqual(settings.saved_key(settings.OFFICIAL), self.body["key"])
        self.assertEqual(settings.saved_key("https://api.deepseek.com.example.org"), "")
        self.assertNotIn(self.body["key"], r.text)
        self.assertTrue(self.client.get(self.path).json()["remembered"])

    def test_reject_foreign_origins_and_custom_endpoint_without_forwarding(self):
        for headers in [{}, {**self.headers, "Origin": "https://other.example"},
                        {**self.headers, "Sec-Fetch-Site": "cross-site"}]:
            self.assertEqual(self.client.post(self.path, json=self.body, headers=headers).status_code, 403)
        os.environ["DEEPSEEK_BASE_URL"] = "https://example.com"
        self.assertEqual(self.client.post(self.path, json=self.body, headers=self.headers).status_code, 409)
        self.remote.assert_not_called()
        self.vault.CredWrite.assert_not_called()

    def test_provider_error_or_invalid_key_never_overwrites_or_echoes(self):
        os.environ["DEEPSEEK_API_KEY"] = "previous-fixture"
        for code in (400, 401, 429, 500):
            self.remote.return_value = httpx.Response(code, text=self.body["key"])
            r = self.client.post(self.path, json=self.body, headers=self.headers)
            self.assertNotEqual(r.status_code, 200)
            self.assertNotIn(self.body["key"], r.text)
        r = self.client.post(self.path, json={"key": [self.body["key"]]}, headers=self.headers)
        self.assertEqual(r.status_code, 422)
        self.assertNotIn(self.body["key"], r.text)
        self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "previous-fixture")
        self.vault.CredWrite.assert_not_called()

    def test_transport_is_opt_in_local_and_scoped_to_the_official_api(self):
        path = self.path + "/connection?direct=true"
        self.assertEqual(self.client.post(path).status_code, 403)
        self.assertEqual(settings.transport_options(settings.OFFICIAL), {})
        state = self.client.post(path, headers=self.headers).json()
        self.assertTrue(state["direct"])
        self.remote.assert_not_called()
        with patch("openai.DefaultHttpxClient") as sync, patch("openai.DefaultAsyncHttpxClient") as asynchronous:
            self.assertEqual(settings.transport_options("https://other.example/v1"), {})
            self.assertIn("http_client", settings.transport_options(settings.OFFICIAL))
            self.assertIn("http_client", settings.transport_options(settings.OFFICIAL, asynchronous=True))
            for factory in (sync, asynchronous):
                factory.assert_called_once_with(trust_env=False, follow_redirects=False)
        self.client.post(self.path, json={"key": "Bearer dummy-test-key"}, headers=self.headers).raise_for_status()
        self.assertFalse(self.remote.call_args.kwargs["trust_env"])
        self.assertEqual(self.remote.call_args.kwargs["headers"]["Authorization"], "Bearer dummy-test-key")
        self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "dummy-test-key")
        state = self.client.post(self.path + "/connection?direct=false", headers=self.headers).json()
        self.assertFalse(state["direct"])
        self.assertTrue(state["configured"])
        self.remote.assert_called_once()
