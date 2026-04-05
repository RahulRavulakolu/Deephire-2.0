#!/usr/bin/env python3
"""
DeepHire 2.0 — Database Initialization & Setup Verification (MongoDB)
Run this after starting MongoDB and before launching services.
"""
import asyncio
import os
import sys
from pathlib import Path

# Load .env
env_file = Path(__file__).parent / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, _, val = line.partition('=')
            os.environ.setdefault(key.strip(), val.strip())

MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://localhost:27017")


async def main():
    print("🔧 DeepHire 2.0 — Setup Verification (MongoDB)")
    print("=" * 50)

    # Check GROQ key
    groq_key = os.environ.get("GROQ_API_KEY", "")
    if not groq_key or "YOUR_GROQ" in groq_key:
        print("❌ GROQ_API_KEY not set!")
        print("   1. Go to https://console.groq.com/ (free)")
        print("   2. Create an API key")
        print("   3. Add to .env: GROQ_API_KEY=gsk_...")
        return False
    print(f"✅ GROQ_API_KEY: {groq_key[:12]}...{groq_key[-6:]}")

    # Check MongoDB
    try:
        from motor.motor_asyncio import AsyncIOMotorClient
        client = AsyncIOMotorClient(MONGODB_URI, serverSelectionTimeoutMS=2000)
        info = await client.server_info()
        print(f"✅ MongoDB: Connected to v{info.get('version')} at {MONGODB_URI}")

        # Initialize Data
        from backend.common.models import init_db
        await init_db(MONGODB_URI)
        print("✅ MongoDB schema/collections initialized and seeded if empty")

    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}")
        print("   Make sure MongoDB is running and credentials in .env are correct")
        return False


    # Test Groq API
    try:
        from groq import AsyncGroq
        client = AsyncGroq(api_key=groq_key)
        resp = await client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": "Say 'DeepHire OK' in 3 words max"}],
            max_tokens=10,
            temperature=0.1,
        )
        reply = resp.choices[0].message.content
        print(f"✅ Groq API: {reply.strip()}")
    except Exception as e:
        print(f"❌ Groq API test failed: {e}")
        return False

    print("\n" + "=" * 50)
    print("✅ All checks passed! Ready to start DeepHire 2.0")
    print("\nRun: python dev.py")
    print("  OR: docker-compose up -d")
    return True


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
