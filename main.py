import argparse
import json

from src.ingest import ingest_directory
from src.logging_config import setup_logging
from src.query import ask_question, retrieve_only


def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser(
        description="Production RAG using LlamaIndex and Qdrant"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Ingest documents into Qdrant",
    )

    ingest_parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing documents",
    )

    ingest_parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate Qdrant collection",
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a question from indexed documents",
    )

    ask_parser.add_argument(
        "question",
        help="Question to ask",
    )


    retrieve_parser = subparsers.add_parser(
        "retrieve",
        help="Only retrieve matching chunks without LLM answer",
    )

    retrieve_parser.add_argument(
        "question",
        help="Question to retrieve chunks for",
    )

    args = parser.parse_args()

    if args.command == "ingest":
        result = ingest_directory(
            data_dir=args.data_dir,
            reset=args.reset,
        )

        print(json.dumps(result, indent=2))

    elif args.command == "ask":
        result = ask_question(
            question=args.question,
        )

        print("\nANSWER:\n")
        print(result["answer"])

        # Sources suppressed from console output for privacy.
        print("\nSOURCES: (suppressed)\n")

        print(f"\nRetrieval: {result['retrieval_time_seconds']} sec")
        print(f"Total: {result['total_time_seconds']} sec")

    elif args.command == "retrieve":
        result = retrieve_only(
            question=args.question,
        )

        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()