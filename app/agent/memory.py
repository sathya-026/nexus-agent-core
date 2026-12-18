"""
Conversation-intent tracking. Everything else this module used to do —
loading history, reconstructing an OpenAI messages array — is now owned
by the LangGraph checkpointer. This is the one piece that's genuinely
independent of message replay.
"""

import logging

from langchain_core.messages import BaseMessage

logger = logging.getLogger(__name__)


async def update_conversation_intent(
    redis,
    conversation_id: str,
    recent_messages: list[BaseMessage],
    window_size: int = 5,
) -> None:
    from app.agent.query_router.embedder import embed_async, blend_embeddings
    from app.agent.query_router.cache import set_conversation_intent, ConversationIntentData

    assistant_messages = [
        m.content for m in recent_messages if m.type == "ai" and m.content
    ]
    window = assistant_messages[-window_size:]
    if not window:
        logger.debug("No assistant messages to build conversation intent for %s", conversation_id)
        return

    try:
        embeddings = await embed_async(window)
        conversation_embedding = blend_embeddings(
            embeddings, weights=[1.0 / len(embeddings)] * len(embeddings),
        )
        data: ConversationIntentData = {
            "conversation_embedding": conversation_embedding, "turn_count": len(window),
        }
        await set_conversation_intent(redis, conversation_id, data)
    except Exception as e:
        logger.warning("Failed to update conversation intent for %s: %s", conversation_id, str(e))