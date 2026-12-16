"""Flask entry point for the Arabic MedMatch interface."""
import os

from dotenv import load_dotenv
from flask import Flask, abort, jsonify, render_template, request

from catalog import EDA_LIST, MedicineCatalog, normalize
from health_sources import search_health_topics
from workflow import (
    FOCUSES,
    build_chat_chain,
    build_health_search_chain,
    build_workflow,
    valid_chat_response,
    valid_health_search,
)

EXAMPLES = ["سيتال ٥٠٠ مجم", "بانادول أدفانس", "بروفين ٤٠٠ مجم"]
URGENT_PATTERNS = (
    "صعوبة التنفس", "صعوبة في التنفس", "صعوبة بالتنفس", "مش قادر اتنفس",
    "مش قادرة اتنفس", "مش عارف اتنفس", "مش قادر اخد نفسي", "ضيق التنفس",
    "ضيق نفس", "نهجان شديد", "ألم شديد في الصدر", "الم شديد في الصدر",
    "وجع شديد في الصدر", "ألم في الصدر", "الم في الصدر", "وجع في الصدر",
    "نزيف شديد", "نزيف مش بيقف", "جلطة", "اعوجاج الفم", "مش قادر يتكلم",
    "تشنجات مستمرة", "تسمم", "زرقة", "فقدان الوعي", "اغمى عليه", "اغمى عليها",
    "trouble breathing", "difficulty breathing", "severe shortness of breath",
    "severe chest pain", "chest pain", "heavy bleeding", "stroke", "seizure",
    "poisoning", "unconscious", "blue lips",
)

load_dotenv()
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32768
catalog = MedicineCatalog()
workflow = build_workflow(catalog)


@app.get("/")
def home():
    query = request.args.get("q", "").strip()[:100]
    product_id = request.args.get("p", "")
    candidates = catalog.find(query)
    result = None

    if product_id:
        if product_id not in catalog.products:
            abort(404)
        result = workflow.invoke({"product_id": product_id})
    elif len(candidates) == 1:
        result = workflow.invoke({"product_id": candidates[0].id})

    return render_search(query, result=result, candidates=candidates)


@app.post("/explain")
def explain():
    product_id = request.form.get("p", "")
    focus = request.form.get("focus", "")
    query = request.form.get("q", "").strip()[:100]
    if product_id not in catalog.products:
        abort(404)
    if focus not in FOCUSES:
        abort(400)
    result = workflow.invoke({"product_id": product_id, "focus": focus})
    return render_search(query, result=result, candidates=catalog.find(query), focus=focus)


def render_search(query, result=None, candidates=None, focus="match"):
    return render_template(
        "index.html",
        query=query,
        result=result,
        candidates=candidates or [],
        focus=focus,
        focuses=FOCUSES,
        examples=EXAMPLES,
        source=EDA_LIST,
        count=len(catalog.products),
    )


@app.get("/catalog")
def directory():
    return render_template("catalog.html", products=catalog.products.values(), source=EDA_LIST)


@app.get("/chat")
def chat():
    return render_template("chat.html", source=EDA_LIST)


@app.post("/api/chat")
def chat_api():
    if not request.is_json:
        return jsonify(error="الطلب لازم يكون بصيغة JSON."), 400
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="صيغة الطلب غير صحيحة."), 400

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip() or len(message) > 1000:
        return jsonify(error="اكتب سؤالًا من 1 إلى 1000 حرف."), 400
    message = message.strip()

    history = payload.get("history", [])
    if not isinstance(history, list) or len(history) > 6:
        return jsonify(error="سجل المحادثة غير صالح."), 400
    safe_history = []
    for turn in history:
        if (
            not isinstance(turn, dict)
            or turn.get("role") not in {"user", "assistant"}
            or not isinstance(turn.get("content"), str)
            or len(turn["content"]) > 1000
        ):
            return jsonify(error="سجل المحادثة غير صالح."), 400
        safe_history.append((turn["role"], turn["content"]))

    normalized_message = normalize(message)
    if any(normalize(pattern) in normalized_message for pattern in URGENT_PATTERNS):
        return jsonify(
            answer=(
                "الأعراض اللي ذكرتها ممكن تحتاج تقييمًا عاجلًا. اتصل بخدمات الطوارئ المحلية "
                "أو توجّه لأقرب طوارئ الآن؛ ما تستناش رد الشات."
            ),
            sources=[],
        )
    arabic_question = any("\u0600" <= character <= "\u06ff" for character in message)
    try:
        chain = build_chat_chain()
        search_chain = build_health_search_chain()
        if chain is None or search_chain is None:
            return jsonify(error="الشات يحتاج ربط Gemini بمفتاح API أو تشغيل موديل Ollama محليًا."), 503

        search_term = message[:120]
        if arabic_question:
            search_result = search_chain.invoke({"question": message})
            if not valid_health_search(search_result):
                app.logger.warning("Health search model returned an invalid query")
                return jsonify(error="تعذر تجهيز بحث طبي موثوق. حاول صياغة السؤال بشكل أبسط."), 502
            search_term = search_result["term"].strip()
        health_sources = search_health_topics(search_term)
    except (OSError, ValueError):
        app.logger.exception("MedlinePlus health-topic search failed")
        return jsonify(error="تعذر الوصول إلى مصادر MedlinePlus حاليًا. حاول مرة أخرى لاحقًا."), 503
    except Exception:
        app.logger.exception("Health chat preparation failed")
        return jsonify(error="حصلت مشكلة أثناء تجهيز السؤال. حاول مرة أخرى لاحقًا."), 502

    if not health_sources:
        return jsonify(
            error="لم نعثر على صفحة صحية موثوقة مناسبة للسؤال؛ جرّب كلمات أوضح أو اسأل مختصًا."
        ), 404

    catalog_context = "\n".join(
        f"{product.name} | {', '.join(f'{name} {strength}' for name, strength in product.ingredients.items())} "
        f"| {product.form_label} | {product.route_label} | {product.source}"
        for product in catalog.products.values()
    )
    health_context = "\n\n".join(
        f"[{index}] {source['title']}\nURL: {source['url']}\n{source['summary']}"
        for index, source in enumerate(health_sources)
    )
    catalog_source_index = len(health_sources)
    health_context += (
        f"\n\n[{catalog_source_index}] كتالوج MedMatch المحلي وبيانات المصدر:\n"
        f"{catalog_context}\nقائمة هيئة الدواء المصرية: {EDA_LIST}"
    )
    try:
        response = chain.invoke({
            "health_context": health_context,
            "catalog_context": catalog_context,
            "history": safe_history,
            "question": message,
        })
    except Exception:
        app.logger.exception("Chat model request failed")
        return jsonify(error="حصلت مشكلة أثناء الاتصال بالموديل. حاول مرة أخرى لاحقًا."), 502

    if not valid_chat_response(response, catalog_source_index + 1):
        app.logger.warning("Chat model returned an invalid response")
        return jsonify(error="الموديل رجّع ردًا غير صالح. حاول صياغة السؤال مرة أخرى."), 502

    available_sources = health_sources + [{
        "title": "قائمة هيئة الدواء المصرية · كتالوج MedMatch",
        "url": EDA_LIST,
    }]
    return jsonify(
        answer=response["answer"].strip(),
        sources=[
            {"label": available_sources[index]["title"], "url": available_sources[index]["url"]}
            for index in response["sources"]
        ],
    )


if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5000")))
