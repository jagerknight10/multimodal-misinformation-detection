import base64
import json
import mimetypes
import os
import ssl
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit


def load_env_file(path=None):
    """Load simple KEY=value entries without overriding existing environment variables."""
    env_path = path or os.environ.get("SOCLAAS_ENV_FILE") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")
    if not os.path.isfile(env_path):
        return
    with open(env_path, encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if key.startswith("export "):
                key = key[7:].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ.setdefault(key, value)


class SoCLaaSError(RuntimeError):
    pass


class SoCLaaSClient:
    def __init__(self, base_url=None, api_key=None, model=None, timeout=180,
                 max_retries=5, insecure_tls=False):
        load_env_file()
        raw_base_url = (base_url or os.environ.get("SOCLAAS_BASE_URL", "")).rstrip("/")
        parsed_base_url = urlsplit(raw_base_url)
        base_path = parsed_base_url.path.rstrip("/")
        if base_path.endswith("/v1"):
            base_path = base_path[:-3]
        self.base_url = urlunsplit((
            parsed_base_url.scheme, parsed_base_url.netloc, base_path,
            parsed_base_url.query, parsed_base_url.fragment,
        )).rstrip("/")
        self.api_key = api_key or os.environ.get("SOCLAAS_API_KEY", "")
        if not self.base_url or not self.api_key:
            raise SoCLaaSError(
                "Set SOCLAAS_BASE_URL and SOCLAAS_API_KEY before calling SoCLaaS."
            )
        self.model = model or os.environ.get("SOCLAAS_MODEL", "qwen3-vl:32b")
        self.timeout = timeout
        self.max_retries = max_retries
        if insecure_tls:
            self.ssl_context = ssl._create_unverified_context()
        else:
            ca_bundle = os.environ.get("SOCLAAS_CA_BUNDLE")
            if not ca_bundle:
                try:
                    import certifi
                    ca_bundle = certifi.where()
                except ImportError:
                    ca_bundle = None
            self.ssl_context = ssl.create_default_context(
                cafile=ca_bundle
            )

    def _post(self, path, payload):
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/{path.lstrip('/')}",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout,
                                            context=self.ssl_context) as response:
                    body = response.read().decode("utf-8", errors="replace")
                    if not body.strip():
                        raise SoCLaaSError(
                            f"SoCLaaS returned an empty body for /v1/{path.lstrip('/')} "
                            f"(HTTP {response.status})")
                    try:
                        return json.loads(body)
                    except json.JSONDecodeError as exc:
                        excerpt = body[:500].replace("\n", " ")
                        raise SoCLaaSError(
                            f"SoCLaaS returned non-JSON for /v1/{path.lstrip('/')} "
                            f"(HTTP {response.status}): {excerpt!r}") from exc
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code not in {408, 429, 500, 502, 503, 504} or attempt >= self.max_retries:
                    raise SoCLaaSError(f"HTTP {exc.code}: {detail[:1000]}") from exc
                time.sleep(min(60, 2 ** attempt))
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt >= self.max_retries:
                    raise SoCLaaSError(str(exc)) from exc
                time.sleep(min(60, 2 ** attempt))
        raise SoCLaaSError("request failed")

    def models(self):
        request = urllib.request.Request(
            f"{self.base_url}/v1/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout,
                                        context=self.ssl_context) as response:
                body = response.read().decode("utf-8", errors="replace")
                if not body.strip():
                    raise SoCLaaSError(
                        f"SoCLaaS returned an empty body for /v1/models "
                        f"(HTTP {response.status})")
                try:
                    return json.loads(body)
                except json.JSONDecodeError as exc:
                    excerpt = body[:500].replace("\n", " ")
                    raise SoCLaaSError(
                        f"SoCLaaS returned non-JSON for /v1/models "
                        f"(HTTP {response.status}): {excerpt!r}") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise SoCLaaSError(f"HTTP {exc.code}: {detail[:1000]}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise SoCLaaSError(str(exc)) from exc

    @staticmethod
    def image_data_url(image_path):
        mime = mimetypes.guess_type(image_path)[0] or "application/octet-stream"
        with open(image_path, "rb") as stream:
            encoded = base64.b64encode(stream.read()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    def responses(self, caption, image_path, instructions, tools=None,
                  temperature=0.0, max_output_tokens=1200):
        content = [
            {"type": "input_text", "text": f"News caption:\n{caption}"},
            {"type": "input_image", "image_url": self.image_data_url(image_path),
             "detail": "high"},
        ]
        payload = {
            "model": self.model,
            "instructions": instructions,
            "input": [{"role": "user", "content": content}],
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if tools:
            payload["tools"] = tools
        started = time.monotonic()
        response = self._post("responses", payload)
        response["_runtime_seconds"] = round(time.monotonic() - started, 3)
        return response

    def responses_text(self, prompt, instructions, tools=None,
                       temperature=0.0, max_output_tokens=1000,
                       tool_choice=None):
        """Text-only Responses call, used for gateway-executed web retrieval."""
        payload = {
            "model": self.model,
            "instructions": instructions,
            "input": prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        started = time.monotonic()
        response = self._post("responses", payload)
        response["_runtime_seconds"] = round(time.monotonic() - started, 3)
        return response

    def chat_completions(self, caption, image_path, instructions,
                         temperature=0.0, max_tokens=1200):
        """Vision-preserving fallback using the gateway's low-transformation chat endpoint."""
        return self.chat_completions_with_evidence(
            caption, image_path, "", instructions, temperature, max_tokens)

    def chat_media(self, prompt, frames, instructions, temperature=0.0,
                   max_tokens=1600):
        """Send ordered frames with their references; no video gateway format assumed."""
        content = [{"type": "text", "text": prompt}]
        # The Qwen3-VL gateway accepts at most four images. Keep every frame in
        # ordered contact sheets instead of silently discarding observations.
        import math
        group_size = max(1, math.ceil(len(frames) / 4))
        for offset in range(0, len(frames), group_size):
            group = frames[offset:offset + group_size]
            descriptions = []
            for frame in group:
                timestamp = frame.get("time_seconds")
                when = f" at {timestamp:.3f} seconds" if timestamp is not None else " (time unknown)"
                descriptions.append(f"Frame {frame['reference']}{when}")
            if len(group) == 1:
                image_url = self.image_data_url(group[0]['path'])
            else:
                import io
                from PIL import Image, ImageDraw, ImageOps
                panels = []
                for frame, description in zip(group, descriptions):
                    with Image.open(frame['path']) as original:
                        panel = ImageOps.exif_transpose(original).convert('RGB')
                        panel.thumbnail((1024, 768))
                        panel = panel.copy()
                    panels.append((panel, description))
                width = max(panel.width for panel, _ in panels)
                sheet = Image.new('RGB', (width, sum(panel.height + 28 for panel, _ in panels)), 'white')
                draw = ImageDraw.Draw(sheet)
                top = 0
                for panel, description in panels:
                    draw.text((5, top + 6), description, fill='black')
                    sheet.paste(panel, (0, top + 28))
                    top += panel.height + 28
                buffer = io.BytesIO()
                sheet.save(buffer, format='JPEG', quality=90)
                image_url = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
            content.append({"type": "text", "text":
                            "Ordered frames, top to bottom:\n" + "\n".join(descriptions)})
            content.append({"type": "image_url", "image_url": {
                "url": image_url, "detail": "high"}})
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": instructions},
                         {"role": "user", "content": content}],
            "temperature": temperature, "max_tokens": max_tokens,
        }
        if self.model.startswith("qwen3.5"):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return self._post("chat/completions", payload)

    def transcribe(self, audio_path, model="whisper-large-v3"):
        """Use the OpenAI-compatible transcription endpoint; preserve the full reply."""
        import uuid
        boundary = "video-" + uuid.uuid4().hex
        with open(audio_path, "rb") as stream:
            audio = stream.read()
        mime = mimetypes.guess_type(str(audio_path))[0] or "audio/wav"
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
            f"{model}\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="response_format"\r\n\r\n'
            f"verbose_json\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode() + audio + f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(
            f"{self.base_url}/v1/audio/transcriptions", data=body,
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout,
                                        context=self.ssl_context) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise SoCLaaSError(f"Transcription HTTP {exc.code}") from exc

    def chat_completions_with_evidence(self, caption, image_path, evidence, instructions,
                                       temperature=0.0, max_tokens=1200,
                                       reasoning_effort=None):
        """One multimodal judgment call; evidence is passed as ordinary user text."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": [
                    {"type": "text", "text": f"News caption:\n{caption}\n\n{evidence}"},
                    {"type": "image_url", "image_url": {
                        "url": self.image_data_url(image_path), "detail": "high"
                    }},
                ]},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # Qwen 3.5 emits a long hidden reasoning trace by default. The trace
        # can consume the entire completion budget before the benchmark labels
        # are produced, so disable extended thinking for evaluation calls.
        if self.model.startswith("qwen3.5"):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["think"] = False
            payload["reasoning_effort"] = "none"
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        started = time.monotonic()
        response = self._post("chat/completions", payload)
        response["_runtime_seconds"] = round(time.monotonic() - started, 3)
        return response

    @staticmethod
    def text_from_response(response):
        if response.get("output_text"):
            return response["output_text"]
        chunks = []
        for item in response.get("output", []):
            for content in item.get("content", []):
                if content.get("type") in {"output_text", "text"}:
                    chunks.append(content.get("text", ""))
        return "\n".join(chunks)

    @staticmethod
    def text_from_chat_response(response):
        choices = response.get("choices", [])
        if not choices:
            return ""
        message = choices[0].get("message", {})
        content = message.get("content")
        if content is None:
            content = ""
        if isinstance(content, str):
            if content.strip():
                return content
            # Some reasoning-capable chat models place the full response in a
            # separate reasoning field and leave content empty.
            reasoning = message.get("reasoning", "")
            return reasoning if isinstance(reasoning, str) else ""
        extracted = ""
        if isinstance(content, list):
            extracted = "\n".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if extracted.strip():
            return extracted
        reasoning = message.get("reasoning", "")
        return reasoning if isinstance(reasoning, str) else ""
