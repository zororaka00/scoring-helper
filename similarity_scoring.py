"""
Tweet Similarity Scoring using Gemini Embeddings and PostgreSQL
This script demonstrates:
1. Embedding tweets using Google's Gemini API
2. Storing embeddings in PostgreSQL with pgvector
3. Finding similar tweets using cosine similarity
"""

import asyncio
import json
import os
from typing import List, Dict, Tuple, Optional
import numpy as np
from google import genai
from google.genai import types
from prisma import Prisma
from dotenv import load_dotenv


class SimilarityHelper:
    """
    Helper class for tweet similarity scoring using Gemini embeddings
    and PostgreSQL with pgvector extension
    """
    
    def __init__(self, api_key: Optional[str] = None, output_dim: int = 768, log_path: Optional[str] = None):
        """
        Initialize SimilarityHelper with Gemini API client and Prisma database
        
        Args:
            api_key: Gemini API key (defaults to env variable GEMINI_API_KEY)
            output_dim: Dimension of output embedding (default: 768)
            log_path: Path to the txt file to persist logs/output
        """
        # Load environment variables
        load_dotenv()
        
        # Initialize Gemini client
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=self.api_key)
        self.output_dim = output_dim
        
        # Initialize Prisma client
        self.db = Prisma()
        
        # Logging setup
        self.log_path = log_path or "similarity_scoring_output.txt"

    def log(self, message: str) -> None:
        """
        Log message to stdout and append to the configured txt file.
        """
        print(message)
        try:
            with open(self.log_path, 'a', encoding='utf-8') as fp:
                fp.write(f"{message}\n")
        except Exception:
            # Fail-safe: don't crash the flow if logging to file fails
            pass
    
    def load_tweets_from_json(self, filepath: str = "tweets.json") -> List[Dict]:
        """
        Load tweets from JSON file
        
        Args:
            filepath: Path to JSON file containing tweets
            
        Returns:
            List of tweet dictionaries
        """
        with open(filepath, 'r') as f:
            tweets = json.load(f)
        return tweets
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text using Gemini API
        
        Args:
            text: Input text to embed
            
        Returns:
            List of floats representing the normalized embedding vector
        """
        result = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=text,
            config=types.EmbedContentConfig(
                task_type="SEMANTIC_SIMILARITY",
                output_dimensionality=self.output_dim
            )
        )
        
        # Normalize the embedding for consistency
        embedding_values = np.array(result.embeddings[0].values)
        normalized_embedding = embedding_values / np.linalg.norm(embedding_values)
        
        return normalized_embedding.tolist()
    
    def _embedding_to_postgres_format(self, embedding: List[float]) -> str:
        """
        Convert embedding list to PostgreSQL vector format string
        
        Args:
            embedding: List of floats representing the embedding
            
        Returns:
            String in PostgreSQL vector format
        """
        return '[' + ','.join(map(str, embedding)) + ']'
    
    async def insert_tweets_with_embeddings(self, tweets: List[Dict]) -> None:
        """
        Insert tweets with their embeddings into PostgreSQL database
        
        Args:
            tweets: List of tweet dictionaries with tweet_id and tweet_text
        """
        await self.db.connect()
        
        try:
            for tweet in tweets:
                self.log(f"Processing tweet {tweet['tweet_id']}: {tweet['tweet_text'][:50]}...")
                
                # Generate embedding
                embedding = self.generate_embedding(tweet['tweet_text'])
                
                # Convert embedding to PostgreSQL vector format
                embedding_str = self._embedding_to_postgres_format(embedding)
                
                # Insert or update tweet with embedding
                # Using raw query because Prisma doesn't fully support pgvector yet
                await self.db.execute_raw(
                    f"""
                    INSERT INTO tweets (tweet_id, tweet_text, embedding, created_at, updated_at)
                    VALUES ($1, $2, $3::vector, NOW(), NOW())
                    ON CONFLICT (tweet_id) 
                    DO UPDATE SET 
                        tweet_text = $2,
                        embedding = $3::vector,
                        updated_at = NOW()
                    """,
                    tweet['tweet_id'],
                    tweet['tweet_text'],
                    embedding_str
                )
                
                self.log(f"✓ Inserted tweet {tweet['tweet_id']} with embedding")
            
            self.log(f"\n✓ Successfully inserted {len(tweets)} tweets with embeddings")
            
        finally:
            await self.db.disconnect()
    
    async def find_similar_tweets(
        self, 
        query_text: str, 
        top_k: int = 3
    ) -> List[Tuple[int, str, float]]:
        """
        Find top K most similar tweets to the query text using cosine similarity
        
        Args:
            query_text: Input text to search for similar tweets
            top_k: Number of top similar tweets to return (default: 3)
            
        Returns:
            List of tuples containing (tweet_id, tweet_text, similarity_score)
        """
        await self.db.connect()
        
        try:
            # Generate embedding for query text
            self.log(f"\nSearching for tweets similar to: '{query_text}'")
            query_embedding = self.generate_embedding(query_text)
            query_embedding_str = self._embedding_to_postgres_format(query_embedding)
            
            # Use PostgreSQL's cosine similarity operator (<=>)
            # Lower distance = higher similarity
            # We convert to similarity score: 1 - distance
            results = await self.db.query_raw(
                f"""
                SELECT 
                    tweet_id,
                    tweet_text,
                    1 - (embedding <=> $1::vector) as similarity_score
                FROM tweets
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> $1::vector
                LIMIT $2
                """,
                query_embedding_str,
                top_k
            )
            
            # Format results
            similar_tweets = [
                (row['tweet_id'], row['tweet_text'], float(row['similarity_score']))
                for row in results
            ]
            
            return similar_tweets
            
        finally:
            await self.db.disconnect()
    
    async def display_similar_tweets(self, query_text: str, top_k: int = 3) -> None:
        """
        Display top K similar tweets in a formatted way
        
        Args:
            query_text: Input text to search for similar tweets
            top_k: Number of top similar tweets to return
        """
        similar_tweets = await self.find_similar_tweets(query_text, top_k)
        
        self.log("\n" + "=" * 80)
        self.log(f"TOP {top_k} SIMILAR TWEETS")
        self.log("=" * 80)
        self.log(f"Query: {query_text}\n")
        
        for rank, (tweet_id, tweet_text, similarity_score) in enumerate(similar_tweets, 1):
            self.log(f"Rank {rank}:")
            self.log(f"  Tweet ID: {tweet_id}")
            self.log(f"  Similarity Score: {similarity_score:.4f}")
            self.log(f"  Tweet Text: {tweet_text}")
            self.log("-" * 80)


async def main():
    """
    Main function to demonstrate the embedding and similarity search workflow
    """
    # Initialize SimilarityHelper
    helper = SimilarityHelper()
    
    # Reset log file and write a header
    try:
        with open(helper.log_path, 'w', encoding='utf-8') as fp:
            fp.write("TWEET SIMILARITY SCORING WITH GEMINI EMBEDDINGS\n")
            fp.write("=" * 80 + "\n")
    except Exception:
        pass

    helper.log("=" * 80)
    helper.log("TWEET SIMILARITY SCORING WITH GEMINI EMBEDDINGS")
    helper.log("=" * 80)
    
    # Step 1: Load tweets from JSON
    helper.log("\n[Step 1] Loading tweets from JSON file...")
    tweets = helper.load_tweets_from_json()
    helper.log(f"✓ Loaded {len(tweets)} tweets")
    
    # Step 2: Insert tweets with embeddings
    helper.log("\n[Step 2] Generating embeddings and inserting into database...")
    await helper.insert_tweets_with_embeddings(tweets)
    
    # Step 3: Example similarity searches
    helper.log("\n[Step 3] Performing similarity searches...")
    
    # Example 1: Search for fitness-related tweets
    await helper.display_similar_tweets(
        "I love exercising and staying healthy",
        top_k=3
    )
    
    # Example 2: Search for technology-related tweets
    await helper.display_similar_tweets(
        "Artificial intelligence is changing the world",
        top_k=3
    )
    
    # Example 3: Search for food-related tweets
    await helper.display_similar_tweets(
        "Great restaurant with delicious food",
        top_k=3
    )


if __name__ == "__main__":
    asyncio.run(main())
