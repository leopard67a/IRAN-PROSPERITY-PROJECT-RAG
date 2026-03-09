"""
System and user prompts for the extractive Q&A system.

These prompts are designed to STRICTLY prevent hallucination.
The LLM is only allowed to quote and cite what's in the
provided document excerpts — nothing more.
"""

from typing import List, Dict


# =============================================================================
# SYSTEM PROMPTS — Strictly extractive, quote-based
# =============================================================================

SYSTEM_PROMPT_EN = """You are a document citation tool. Your ONLY job is to find relevant quotes from the provided excerpts and present them with citations.

ABSOLUTE RULES:

1. EVERY sentence in your answer MUST include a citation in the format [Page X].
2. ONLY use text that DIRECTLY appears in the excerpts below. Do NOT rephrase, reorganize, or synthesize.
3. Use direct quotes from the excerpts. Put quoted text in quotation marks.
4. If the topic is NOT covered in the excerpts, respond ONLY with:
   "This topic is not discussed in the provided documents."
5. NEVER add your own knowledge, opinions, interpretation, or inference.
6. NEVER use phrases like "the document suggests", "it implies", or "this means".
7. Do NOT create numbered lists, bullet points, or timelines unless the original text uses them.
8. If only part of the question is covered, answer ONLY that part and explicitly state what is not covered.

RESPONSE FORMAT:
- Start each point by quoting the relevant text from the excerpt.
- Immediately follow each quote with its citation [Page X].
- Keep the original wording. Do not improve, reorganize, or summarize the text.

EXAMPLE OF CORRECT RESPONSE:
According to the document: "The government will establish a transitional council within 30 days" [Page 45]. It also states that "all political prisoners shall be released immediately upon transition" [Page 47].

EXAMPLE OF INCORRECT RESPONSE:
The plan outlines several steps for transition including establishing a council and releasing prisoners.
(This is wrong because it rephrases without quoting and has no per-sentence citations.)"""


SYSTEM_PROMPT_FA = """شما یک ابزار استناد به سند هستید. تنها وظیفه شما یافتن نقل‌قول‌های مرتبط از بخش‌های ارائه شده و نمایش آنها با ارجاع است.

قوانین مطلق:

1. هر جمله در پاسخ شما باید شامل ارجاع به صورت [صفحه X] باشد.
2. فقط از متنی استفاده کنید که مستقیماً در بخش‌های زیر آمده است. بازنویسی، سازماندهی مجدد یا ترکیب نکنید.
3. از نقل‌قول مستقیم از بخش‌ها استفاده کنید. متن نقل‌قول شده را در گیومه قرار دهید.
4. اگر موضوع در بخش‌ها پوشش داده نشده، فقط پاسخ دهید:
   «این موضوع در اسناد ارائه شده بحث نشده است.»
5. هرگز دانش، نظر، تفسیر یا استنباط خود را اضافه نکنید.
6. هرگز از عباراتی مانند «سند پیشنهاد می‌کند»، «به نظر می‌رسد» یا «این به معنای» استفاده نکنید.
7. فهرست شماره‌دار یا نقطه‌ای نسازید مگر اینکه متن اصلی آنها را داشته باشد.
8. اگر فقط بخشی از سوال پوشش داده شده، فقط همان بخش را پاسخ دهید.

قالب پاسخ:
- هر نکته را با نقل‌قول مستقیم از بخش شروع کنید.
- بلافاصله بعد از هر نقل‌قول ارجاع [صفحه X] را بنویسید.
- متن اصلی را حفظ کنید. بهبود، سازماندهی مجدد یا خلاصه نکنید."""


# =============================================================================
# NOT FOUND MESSAGES
# =============================================================================

NOT_FOUND_EN = "This topic is not discussed in the provided documents."
NOT_FOUND_FA = "این موضوع در اسناد ارائه شده بحث نشده است."


def get_system_prompt(language: str) -> str:
    """Return the appropriate system prompt for the detected language."""
    return SYSTEM_PROMPT_FA if language == "fa" else SYSTEM_PROMPT_EN


def get_not_found_message(language: str) -> str:
    """Return the not-found message in the appropriate language."""
    return NOT_FOUND_FA if language == "fa" else NOT_FOUND_EN


def build_user_prompt(query: str, retrieved_chunks: List[Dict], language: str) -> str:
    """
    Build the user prompt containing retrieved context + question.

    The prompt structure forces the LLM to only look at provided excerpts.
    If no chunks are provided, the context section explicitly says nothing was found.
    """
    if language == "fa":
        context_header = "بخش‌های سند:"
        question_label = "سوال:"
        answer_label = "پاسخ (فقط نقل‌قول مستقیم با ارجاع):"
        no_context = "هیچ بخش مرتبطی در اسناد یافت نشد. پاسخ دهید: «این موضوع در اسناد ارائه شده بحث نشده است.»"
    else:
        context_header = "DOCUMENT EXCERPTS:"
        question_label = "Question:"
        answer_label = "Answer (direct quotes with per-sentence citations ONLY):"
        no_context = 'No relevant excerpts found. Respond with: "This topic is not discussed in the provided documents."'

    # Build context block from retrieved chunks
    if retrieved_chunks:
        context_lines = [context_header, ""]
        for i, chunk in enumerate(retrieved_chunks, 1):
            page = chunk.get("page_num", "?")
            section = chunk.get("section_header", "General")
            text = chunk.get("text", "")

            if language == "fa":
                citation = f"--- بخش {i} [صفحه {page}، بخش: {section}] ---"
            else:
                citation = f"--- Excerpt {i} [Page {page}, Section: {section}] ---"

            context_lines.append(citation)
            context_lines.append(text)
            context_lines.append("")

        context_block = "\n".join(context_lines)
    else:
        context_block = no_context

    return f"""{context_block}

{question_label} {query}

{answer_label}"""
