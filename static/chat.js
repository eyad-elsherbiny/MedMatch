const form = document.querySelector("#chat-form");
const input = document.querySelector("#chat-message");
const submit = document.querySelector("#chat-submit");
const log = document.querySelector("#chat-log");
const history = [];

function addMessage(role, text, sources = []) {
  const message = document.createElement("div");
  message.className = `chat-message ${role}`;
  message.textContent = text;
  log.append(message);

  if (sources.length) {
    const links = document.createElement("div");
    links.className = "chat-sources";
    for (const source of sources) {
      const link = document.createElement("a");
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = source.label;
      links.append(link);
    }
    log.append(links);
  }
  log.scrollTop = log.scrollHeight;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message) return;

  addMessage("user", message);
  input.value = "";
  submit.disabled = true;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "تعذر إرسال السؤال.");
    addMessage("assistant", result.answer, result.sources);
    history.push(
      { role: "user", content: message },
      { role: "assistant", content: result.answer },
    );
    if (history.length > 6) history.splice(0, history.length - 6);
  } catch (error) {
    addMessage("error", error.message || "تعذر الاتصال بالمساعد.");
  } finally {
    submit.disabled = false;
    input.focus();
  }
});
