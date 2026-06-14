"""从目录重建向量库（CLI，逻辑与 POST /api/kb/rebuild 一致）"""
from app.config import get_settings
from app.services.kb_service import get_kb_service


if __name__ == "__main__":
    get_settings()
    print("=" * 50)
    print("开始使用通义千问 Embedding 重建向量库")
    print("=" * 50)

    result = get_kb_service().rebuild(drop_old=True)

    print(f"\n文件夹：{result['folder_path']}")
    print(f"文档数：{result['documents_count']}，文本块：{result['chunks_count']}")
    if result["failed_files"]:
        print(f"解析失败 {len(result['failed_files'])} 个文件")
    if result["success"]:
        print(f"\n✅ {result['message']}")
        print(f"Collection：{result['collection_name']}")
    else:
        print(f"\n⚠ {result['message']}")
