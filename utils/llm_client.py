import os
import time
import json
import hashlib
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

class LLMClient:
    def __init__(self, cache_file=".llm_cache.json"):
        self.api_key = os.getenv("GROQ_API_KEY")
        self.client = Groq(api_key=self.api_key)
        self.model = "llama-3.1-8b-instant"
        self.cache_file = cache_file
        self.cache = self._load_cache()

    def _load_cache(self):
        """Loads prompt cache from disk."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r') as f:
                    return json.load(f)
            except:
                return {}
        return {}

    def _save_cache(self):
        """Saves prompt cache to disk."""
        try:
            with open(self.cache_file, 'w') as f:
                json.dump(self.cache, f)
        except Exception as e:
            print(f"Cache save error: {e}")

    def _get_cache_key(self, prompt: str):
        """Generates a unique hash for a prompt."""
        return hashlib.md5(prompt.encode('utf-8')).hexdigest()

    def _call_with_backoff(self, func, *args, **kwargs):
        """Executes a call with exponential backoff for rate limits."""
        max_retries = 3
        base_delay = 2
        for attempt in range(max_retries):
            try:
                # Small base delay between all calls to respect RPM
                time.sleep(1)
                return func(*args, **kwargs)
            except Exception as e:
                if "429" in str(e) and attempt < max_retries - 1:
                    wait_time = base_delay * (2 ** attempt)
                    print(f"Rate limited (429). Retrying in {wait_time}s... (Attempt {attempt + 1})")
                    time.sleep(wait_time)
                else:
                    raise e
        return None

    def generate_json(self, prompt: str):
        """Generates structured JSON output with caching and backoff."""
        cache_key = self._get_cache_key(prompt + "json")
        if cache_key in self.cache:
            return self.cache[cache_key]

        try:
            response = self._call_with_backoff(
                self.client.chat.completions.create,
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a medical data extraction assistant. Always output valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )
            result = response.choices[0].message.content
            self.cache[cache_key] = result
            self._save_cache()
            return result
        except Exception as e:
            print(f"Groq JSON Error: {e}")
            return None

    def generate_text(self, prompt: str):
        """Generates text output with caching and backoff."""
        cache_key = self._get_cache_key(prompt + "text")
        if cache_key in self.cache:
            return self.cache[cache_key]

        try:
            response = self._call_with_backoff(
                self.client.chat.completions.create,
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant for medical document analysis."},
                    {"role": "user", "content": prompt}
                ]
            )
            result = response.choices[0].message.content
            self.cache[cache_key] = result
            self._save_cache()
            return result
        except Exception as e:
            print(f"Groq Text Error: {e}")
            return "Error generating response."
