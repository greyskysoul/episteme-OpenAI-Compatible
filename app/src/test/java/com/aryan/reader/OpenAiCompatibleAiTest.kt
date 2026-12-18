package com.aryan.reader

import com.aryan.reader.shared.OPENAI_COMPATIBLE_PROVIDER
import com.aryan.reader.shared.ReaderAiByokSettings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.StringReader
import java.util.Locale

class OpenAiCompatibleAiTest {

    @Test
    fun `normalizes https base url and appends chat completions path`() {
        assertEquals(
            "https://api.example.com/v1",
            normalizeOpenAiCompatibleBaseUrl("  https://api.example.com/v1/  "),
        )
        assertEquals(
            "https://api.example.com/v1/chat/completions",
            buildOpenAiCompatibleChatCompletionsUrl("https://api.example.com/v1/"),
        )
    }

    @Test
    fun `rejects http and malformed base urls`() {
        assertNull(normalizeOpenAiCompatibleBaseUrl(""))
        assertNull(normalizeOpenAiCompatibleBaseUrl("   "))
        assertNull(normalizeOpenAiCompatibleBaseUrl("http://api.example.com/v1"))
        assertNull(normalizeOpenAiCompatibleBaseUrl("HTTPS:///v1"))
        assertNull(normalizeOpenAiCompatibleBaseUrl("api.example.com/v1"))
        assertNull(normalizeOpenAiCompatibleBaseUrl("https://api.example.com/v1?x=1"))
        assertNull(normalizeOpenAiCompatibleBaseUrl("https://api.example.com/v1#fragment"))
        assertNull(normalizeOpenAiCompatibleBaseUrl("https://user:pass@api.example.com/v1"))
    }

    @Test
    fun `builds standard chat completions payload`() {
        val payload = buildOpenAiCompatiblePayload(
            model = "gpt-test",
            systemInstruction = "system prompt",
            userPrompt = "user prompt",
            temperature = 0.2,
            maxTokens = 1024,
        )

        assertEquals("gpt-test", payload.getString("model"))
        val messages = payload.getJSONArray("messages")
        assertEquals(2, messages.length())
        assertEquals("system", messages.getJSONObject(0).getString("role"))
        assertEquals("system prompt", messages.getJSONObject(0).getString("content"))
        assertEquals("user", messages.getJSONObject(1).getString("role"))
        assertEquals("user prompt", messages.getJSONObject(1).getString("content"))
        assertEquals(0.2, payload.getDouble("temperature"), 0.0001)
        assertEquals(1024, payload.getInt("max_tokens"))
        assertTrue(payload.getBoolean("stream"))
    }

    @Test
    fun `editing the compatible model updates only compatible feature selections`() {
        val settings = ReaderAiByokSettings(
            modelForAll = "gemini:gemini-flash-lite-latest",
            defineModel = "openai_compatible:old-model",
            summarizeModel = "groq:qwen/qwen3-32b",
            recapModel = "openai_compatible:old-model",
        )

        val updated = withOpenAiCompatibleModel(settings, " new-model ")

        assertEquals("new-model", updated.openAiCompatibleModel)
        assertEquals("gemini:gemini-flash-lite-latest", updated.modelForAll)
        assertEquals("openai_compatible:new-model", updated.defineModel)
        assertEquals("groq:qwen/qwen3-32b", updated.summarizeModel)
        assertEquals("openai_compatible:new-model", updated.recapModel)

        val cleared = withOpenAiCompatibleModel(updated, " ")
        assertEquals("", cleared.openAiCompatibleModel)
        assertEquals("", cleared.defineModel)
        assertEquals("", cleared.recapModel)
    }

    @Test
    fun `model picker includes the configured compatible model`() {
        val options = androidAiModelOptions(
            ReaderAiByokSettings(openAiCompatibleModel = "custom-model")
        )
        val option = options.firstOrNull { it.id == "openai_compatible:custom-model" }

        assertNotNull(option)
        assertEquals(OPENAI_COMPATIBLE_PROVIDER, option!!.provider)
        assertEquals("custom-model", option.name)
    }

    @Test
    fun `android model lookup resolves compatible ids`() {
        val model = aiModelById("openai_compatible:gpt-test")

        assertNotNull(model)
        assertEquals(OPENAI_COMPATIBLE_PROVIDER, model!!.provider)
        assertEquals("gpt-test", model.name)
        assertNull(aiModelById("openai_compatible:"))
    }

    @Test
    fun `opencode endpoints get session header and other endpoints do not`() {
        val openCodeHeaders = openAiCompatibleHeaders(
            baseUrl = "https://opencode.ai/inference/go/openai/v1",
            apiKey = "test-key",
            sessionId = "session-test",
            userAgent = "EpistemeReader/test",
        )
        val otherHeaders = openAiCompatibleHeaders(
            baseUrl = "https://api.openai.com/v1",
            apiKey = "test-key",
            sessionId = "session-test",
            userAgent = "EpistemeReader/test",
        )

        assertEquals("Bearer test-key", openCodeHeaders["Authorization"])
        assertEquals("EpistemeReader/test", openCodeHeaders["User-Agent"])
        assertEquals("session-test", openCodeHeaders["x-opencode-session"])
        assertFalse(otherHeaders.containsKey("x-opencode-session"))
        assertFalse(isOpenCodeEndpoint("https://opencode.ai.evil.example/v1"))
    }

    @Test
    fun `simplified chinese locales use a chinese dictionary prompt`() {
        val prompt = aiDefinitionPrompt(Locale.forLanguageTag("zh-CN"), "epistemic")
        val traditionalPrompt = aiDefinitionPrompt(Locale.forLanguageTag("zh-TW"), "epistemic")

        assertTrue(prompt.systemInstruction.contains("简体中文"))
        assertTrue(prompt.userPrompt.contains("请用简体中文"))
        assertTrue(prompt.userPrompt.contains("epistemic"))
        assertFalse(traditionalPrompt.systemInstruction.contains("简体中文"))
        assertTrue(traditionalPrompt.userPrompt.startsWith("Define: "))
    }

    @Test
    fun `parses openai compatible sse deltas including data without a space`() {
        val chunks = mutableListOf<String>()
        val body = """
            : keepalive
            data: {"choices":[{"delta":{"content":"Hello"}}]}

            data:{"choices":[{"delta":{"content":" world"}}]}

            data: [DONE]

        """.trimIndent()

        val result = readOpenAiCompatibleStream(StringReader(body).buffered(), chunks::add)

        assertTrue(result.hasReceivedData)
        assertEquals(listOf("Hello", " world"), chunks)
        assertNull(result.errorMessage)
    }

    @Test
    fun `parses content arrays and ignores null error fields`() {
        val chunks = mutableListOf<String>()
        val body = """
            data: {"error":null,"choices":[{"delta":{"content":[{"type":"text","text":"Hi"}]}}]}

            data: {"choices":[{"delta":{"content":" there"}}]}
        """.trimIndent()

        val result = readOpenAiCompatibleStream(StringReader(body).buffered(), chunks::add)

        assertTrue(result.hasReceivedData)
        assertEquals(listOf("Hi", " there"), chunks)
        assertNull(result.errorMessage)
    }

    @Test
    fun `reports stream error payloads`() {
        val chunks = mutableListOf<String>()
        val body = """
            data: {"error":{"message":"invalid request"}}

            data: {"choices":[{"delta":{"content":"ignored"}}]}
        """.trimIndent()

        val result = readOpenAiCompatibleStream(StringReader(body).buffered(), chunks::add)

        assertFalse(result.hasReceivedData)
        assertEquals("invalid request", result.errorMessage)
        assertTrue(chunks.isEmpty())
    }
}
