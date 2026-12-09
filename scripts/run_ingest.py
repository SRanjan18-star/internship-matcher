#!/usr/bin/env python3
"""
CLI script to run the ingestion pipeline.

Usage:
    python scripts/run_ingest.py --limit 10          # Quick smoke test (10 jobs)
    python scripts/run_ingest.py --limit 100         # Test batch
    python scripts/run_ingest.py                     # Full run (all jobs)
    python scripts/run_ingest.py --use-nim-embeddings  # Use NVIDIA NIM for embeddings
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.ingest import create_pipeline, ParsedJobPosting


async def main():
    parser = argparse.ArgumentParser(description="Run job ingestion pipeline")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of jobs to process (for testing)",
    )
    parser.add_argument(
        "--use-nim-embeddings",
        action="store_true",
        help="Use NVIDIA NIM for embeddings instead of local sentence-transformers",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Max concurrent LLM requests",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for parsed jobs with embeddings (JSONL)",
    )
    parser.add_argument(
        "--raw-data",
        type=str,
        default=None,
        help="Path to raw jobs JSONL file",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        help="Path to parsed jobs cache JSONL file",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Internship Matcher - Ingestion Pipeline")
    print("=" * 60)

    # Create pipeline
    pipeline = await create_pipeline(
        raw_data_path=Path(args.raw_data) if args.raw_data else None,
        cache_path=Path(args.cache) if args.cache else None,
        use_local_embeddings=not args.use_nim_embeddings,
        concurrency=args.concurrency,
    )

    # Run pipeline
    results = await pipeline.run(limit=args.limit)

    # Output results if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n💾 Writing results to {output_path}...")
        with open(output_path, "w") as f:
            for parsed, embedding in results:
                record = {
                    **parsed.model_dump(),
                    "embedding": embedding,
                    "embedding_dim": len(embedding),
                }
                f.write(json.dumps(record) + "\n")
        print(f"✅ Written {len(results)} records")

    # Print summary
    print("\n📊 Summary:")
    print(f"  Jobs processed: {len(results)}")
    print(f"  Cache location: {pipeline.cache.cache_path}")

    # Show sample
    if results:
        print("\n📝 Sample parsed job:")
        sample_parsed, sample_embedding = results[0]
        print(f"  Role: {sample_parsed.role}")
        print(f"  Skills: {sample_parsed.skills[:10]}...")
        print(f"  Location: {sample_parsed.location}")
        print(f"  Remote: {sample_parsed.is_remote}")
        print(f"  Experience: {sample_parsed.experience_level}")
        print(f"  Stipend: {sample_parsed.stipend_min} - {sample_parsed.stipend_max} (cents/month)")
        print(f"  Embedding dim: {len(sample_embedding)}")
        print(f"  Model used: {sample_parsed.model_used}")

    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)