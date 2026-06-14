"""交互式 RAG 问答（CLI，逻辑与 POST /api/chat/ask 一致）"""
from app.config import get_settings
from app.services.rag_service import get_rag_service


def main():
    settings = get_settings()
    print("=" * 50)
    print("金融制度 RAG 问答系统（通义千问）")
    print("=" * 50)
    print(f"模型：{settings.qwen_model}，Collection：{settings.collection_name}")
    print("系统就绪！输入问题开始查询（输入 exit 退出）\n")

    rag = get_rag_service()
    while True:
        query = input("请输入问题：").strip()
        if query.lower() in ("exit", "quit", "退出"):
            print("再见！")
            break
        if not query:
            continue

        print("\n思考中...")
        try:
            result = rag.ask(query)
            print("\n" + "=" * 50)
            print("回答：")
            print(result["answer"])
            print("=" * 50 + "\n")
        except Exception as e:
            print(f"\n❌ 出错：{e}\n")


if __name__ == "__main__":
    main()
