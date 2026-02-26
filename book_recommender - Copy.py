"""
This module implements the core logic of the book recommendation engine.

It uses the Strategy design pattern to allow for interchangeable recommendation algorithms.
The main components are:
- RecommendationStrategy: An abstract base class defining the interface for all strategies.
- ContentBasedRecommender: Recommends books based on feature similarity (genres, pages, etc.).
- PopularityRecommender: Recommends books based on a calculated popularity score.
- HybridRecommender: Combines content-based and popularity scores for a balanced recommendation.
- BookRecommendationEngine: The main user-facing class that uses a selected strategy to get recommendations.
"""

# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from abc import ABC, abstractmethod
import time

# Attempt to import visualization libraries; continue if unavailable
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    VISUALIZATION_AVAILABLE = True
except ImportError:
    VISUALIZATION_AVAILABLE = False

# --- 1. Strategy Pattern: Base Class ---

class RecommendationStrategy(ABC):
    """
    Abstract Base Class for all recommendation strategies.
    
    This defines the common interface that all concrete strategy classes must implement.
    The `recommend` method is the core of the strategy.
    """
    @abstractmethod
    def recommend(self, book_id, n=5):
        """
        Generates recommendations for a given book.

        Args:
            book_id (int): The ID of the book to get recommendations for.
            n (int): The number of recommendations to return.

        Returns:
            pandas.DataFrame: A DataFrame of the top n recommended books.
        """
        pass

# --- 2. Concrete Strategy: Content-Based Recommender ---

class ContentBasedRecommender(RecommendationStrategy):
    """
    Recommends books based on content similarity.

    This strategy works by:
    1. Creating a numerical feature vector for each book.
    2. Calculating the cosine similarity between all pairs of books.
    3. Finding the books most similar to the input book.
    """
    def __init__(self, data):
        """
        Initializes the recommender and pre-computes the similarity matrix.

        Args:
            data (pandas.DataFrame): The preprocessed book data.
        """
        self.data = data.copy()
        self.similarity_matrix = None
        self._prepare()

    def _prepare(self):
        """
        Prepares the data and computes the similarity matrix.
        This is a time-consuming step, so it's done once during initialization.
        """
        print("Initializing ContentBasedRecommender...")
        
        # --- a) Feature Engineering ---
        # One-hot encode genres. Each genre becomes a column with 1 if the book has that genre, 0 otherwise.
        mlb = MultiLabelBinarizer()
        genre_features = mlb.fit_transform(self.data['genres'])
        
        # Normalize numerical features (pages, rating, popularity) to a 0-1 scale.
        # This ensures all features have a similar influence on the similarity calculation.
        scaler = MinMaxScaler()
        numerical_features = scaler.fit_transform(
            self.data[['num_pages', 'average_rating', 'popularity_score']]
        )
        
        # Combine genre features and numerical features into a single feature matrix.
        self.feature_matrix = np.hstack([genre_features, numerical_features])
        
        # --- b) Similarity Matrix Computation ---
        print("Computing similarity matrix... (This may take a while)")
        start_time = time.time()
        
        # Calculate the cosine similarity between all pairs of book feature vectors.
        # The result is a square matrix where matrix[i, j] is the similarity between book i and book j.
        self.similarity_matrix = cosine_similarity(self.feature_matrix)
        
        end_time = time.time()
        print(f"Similarity matrix computed in {end_time - start_time:.2f} seconds.")

    def recommend(self, book_id, n=5):
        """
        Generates recommendations for a given book ID.

        Args:
            book_id (int): The ID of the book.
            n (int): The number of recommendations to return.

        Returns:
            pandas.DataFrame: A DataFrame of recommended books.
        """
        # Find the index of the book in our DataFrame.
        try:
            book_index = self.data[self.data['book_id'] == book_id].index[0]
        except IndexError:
            print(f"Book with ID {book_id} not found.")
            return pd.DataFrame()

        # Get the similarity scores for the input book against all other books.
        similarity_scores = list(enumerate(self.similarity_matrix[book_index]))
        
        # Sort the books based on their similarity scores in descending order.
        sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Get the indices of the top n most similar books, excluding the book itself (which has a score of 1.0).
        top_indices = [i[0] for i in sorted_scores[1:n+1]]
        
        # Return the details of the recommended books.
        return self.data.iloc[top_indices]

# --- 3. Concrete Strategy: Popularity Recommender ---

class PopularityRecommender(RecommendationStrategy):
    """
    Recommends books based on their popularity score.
    
    This is a simple, non-personalized strategy that recommends the most popular
    books in the dataset, regardless of the input book.
    """
    def __init__(self, data):
        """
        Initializes the recommender.

        Args:
            data (pandas.DataFrame): The preprocessed book data.
        """
        print("Initializing PopularityRecommender...")
        # Sort the data by popularity score once during initialization.
        self.popular_books = data.sort_values(by='popularity_score', ascending=False)

    def recommend(self, book_id, n=5):
        """
        Returns the top n most popular books.

        Args:
            book_id (int): The ID of the book (ignored in this strategy, but required by the interface).
            n (int): The number of recommendations to return.

        Returns:
            pandas.DataFrame: A DataFrame of the most popular books.
        """
        # Simply return the top n rows from the pre-sorted DataFrame.
        return self.popular_books.head(n)

# --- 4. Concrete Strategy: Hybrid Recommender ---

class HybridRecommender(RecommendationStrategy):
    """
    Combines content-based similarity with popularity using explicit score normalization.
    
    This strategy aims to provide a balance between "similar" and "popular",
    avoiding recommendations of obscure but similar books. Scores from different
    sources are explicitly normalized to [0, 1] before combining with configurable weights.
    """
    def __init__(self, data, content_recommender):
        """
        Initializes the hybrid recommender.

        Args:
            data (pandas.DataFrame): The preprocessed book data.
            content_recommender (ContentBasedRecommender): An instance of the content recommender
                                                           to get similarity scores from.
        """
        print("Initializing HybridRecommender...")
        self.data = data.copy()
        self.content_recommender = content_recommender

    def _normalize_scores(self, scores):
        """
        Normalizes scores to [0, 1] range using min-max scaling.
        Handles edge case where all scores are identical.
        
        Args:
            scores (np.ndarray): Raw scores to normalize.
            
        Returns:
            np.ndarray: Normalized scores in [0, 1] range.
        """
        scores = np.asarray(scores)
        min_score = scores.min()
        max_score = scores.max()
        
        # Handle edge case: if all scores are the same, return uniform scores
        if max_score == min_score:
            return np.ones_like(scores) * 0.5
        
        # Min-max normalization: (x - min) / (max - min)
        normalized = (scores - min_score) / (max_score - min_score)
        return normalized

    def recommend(self, book_id, n=5, content_weight=0.7, popularity_weight=0.3):
        """
        Generates hybrid recommendations combining normalized scores.

        Args:
            book_id (int): The ID of the book.
            n (int): The number of recommendations to return.
            content_weight (float): Weight for content similarity (default 0.7).
            popularity_weight (float): Weight for popularity (default 0.3).
            
        Raises:
            ValueError: If weights don't sum to 1.0.

        Returns:
            pandas.DataFrame: A DataFrame of hybrid recommended books.
        """
        # Validate weights sum to 1.0
        total_weight = content_weight + popularity_weight
        if not np.isclose(total_weight, 1.0):
            print(f"Warning: Weights sum to {total_weight}, normalizing...")
            content_weight /= total_weight
            popularity_weight /= total_weight
        
        # Find the index of the book.
        try:
            book_index = self.data[self.data['book_id'] == book_id].index[0]
        except IndexError:
            print(f"Book with ID {book_id} not found.")
            return pd.DataFrame()

        # Get content-based similarity scores (already in [0,1] from cosine similarity)
        content_scores = self.content_recommender.similarity_matrix[book_index]
        
        # Normalize content scores explicitly
        normalized_content = self._normalize_scores(content_scores)
        
        # Get popularity scores and normalize them
        popularity_scores = self.data['popularity_score'].values
        normalized_popularity = self._normalize_scores(popularity_scores)
        
        # Calculate hybrid score as weighted combination of normalized scores
        hybrid_scores = (normalized_content * content_weight) + (normalized_popularity * popularity_weight)
        
        # Create a list of (index, score) tuples.
        scored_indices = list(enumerate(hybrid_scores))
        
        # Sort by the hybrid score in descending order.
        sorted_scores = sorted(scored_indices, key=lambda x: x[1], reverse=True)
        
        # Get the top n indices, excluding the input book itself.
        top_indices = [i[0] for i in sorted_scores if i[0] != book_index][:n]
        
        return self.data.iloc[top_indices]

# --- 4b. Flexible Hybrid Recommender (Functional Composition) ---

class FlexibleHybridRecommender(RecommendationStrategy):
    """
    Combines recommendations from arbitrary strategies using functional composition.
    
    This recommender uses a functional approach to compose multiple strategies,
    allowing flexible combinations beyond just content + popularity.
    
    Example: FlexibleHybridRecommender(
        data=df,
        strategies=[content_rec, popularity_rec, collaborative_rec],
        weights=[0.5, 0.3, 0.2]  # Sum must equal 1.0
    )
    """
    def __init__(self, data, strategies, weights):
        """
        Initializes the flexible hybrid recommender.

        Args:
            data (pandas.DataFrame): The preprocessed book data.
            strategies (list): List of RecommendationStrategy instances.
            weights (list): Weights for each strategy (must sum to 1.0).
            
        Raises:
            ValueError: If strategies and weights lengths don't match or weights don't sum to ~1.0.
        """
        if len(strategies) != len(weights):
            raise ValueError(f"Number of strategies ({len(strategies)}) must match weights ({len(weights)})")
        
        total_weight = sum(weights)
        if not np.isclose(total_weight, 1.0):
            raise ValueError(f"Weights must sum to 1.0, got {total_weight}")
        
        print(f"Initializing FlexibleHybridRecommender with {len(strategies)} strategies...")
        self.data = data.copy()
        self.strategies = strategies
        self.weights = np.array(weights)
        self.strategy_names = [s.__class__.__name__ for s in strategies]

    def _strategy_recommend_to_scores(self, strategy, book_id, n_books=None):
        """
        Converts recommendations from a strategy into a scoring vector.
        
        Uses a ranking-based scoring: top recommendation gets highest score,
        linearly decreasing to lower-ranked items.
        
        Args:
            strategy (RecommendationStrategy): The strategy to use.
            book_id (int): Book ID for recommendations.
            n_books (int): Number of books to consider (default: all books).
            
        Returns:
            np.ndarray: Score vector of shape (num_books,).
        """
        n_books = n_books or len(self.data)
        
        # Get all books ranked by this strategy
        all_books_rec = strategy.recommend(book_id, n=n_books)
        
        # Create a score vector
        scores = np.zeros(len(self.data))
        
        # Assign scores based on ranking (1st place gets highest score)
        for rank, idx in enumerate(all_books_rec.index):
            # Ranking score: 1.0 for 1st place, decreasing to 0 for last place
            scores[idx] = 1.0 - (rank / n_books)
        
        return scores

    def recommend(self, book_id, n=5):
        """
        Generates recommendations by combining multiple strategies.
        
        This method:
        1. Gets recommendations from each strategy
        2. Converts them to normalized score vectors
        3. Combines with weighted sum
        4. Returns top-n recommendations

        Args:
            book_id (int): The ID of the book.
            n (int): The number of recommendations to return.

        Returns:
            pandas.DataFrame: A DataFrame of hybrid recommended books.
        """
        try:
            book_index = self.data[self.data['book_id'] == book_id].index[0]
        except IndexError:
            print(f"Book with ID {book_id} not found.")
            return pd.DataFrame()
        
        # Collect scores from each strategy
        combined_scores = np.zeros(len(self.data))
        
        for strategy, weight, name in zip(self.strategies, self.weights, self.strategy_names):
            # Get score vector from this strategy
            strategy_scores = self._strategy_recommend_to_scores(strategy, book_id, n_books=len(self.data))
            
            # Add weighted contribution
            combined_scores += strategy_scores * weight
        
        # Create (index, score) tuples and sort
        scored_indices = list(enumerate(combined_scores))
        sorted_scores = sorted(scored_indices, key=lambda x: x[1], reverse=True)
        
        # Get top n, excluding the input book
        top_indices = [i[0] for i in sorted_scores if i[0] != book_index][:n]
        
        return self.data.iloc[top_indices]

# --- 4c. Concrete Strategy: Collaborative Filtering Recommender ---

class CollaborativeFilteringRecommender(RecommendationStrategy):
    """
    Recommends books using collaborative filtering based on item-item similarity.
    
    This strategy computes an item-item similarity matrix by analyzing how books
    co-occur in similar feature spaces. Books that share genres, authors, or ratings
    are considered "collaboratively similar." Can be combined with other strategies
    using FlexibleHybridRecommender for enhanced recommendations.
    """
    def __init__(self, data):
        """
        Initializes the collaborative filtering recommender.

        Args:
            data (pandas.DataFrame): The preprocessed book data.
        """
        print("Initializing CollaborativeFilteringRecommender...")
        self.data = data.copy()
        self.item_similarity_matrix = None
        self._prepare()

    def _prepare(self):
        """
        Prepares collaborative similarity based on shared genres and metadata.
        """
        print("Computing collaborative item-item similarity matrix...")
        start_time = time.time()
        
        # Create a feature matrix combining genres and metadata
        mlb = MultiLabelBinarizer()
        genre_features = mlb.fit_transform(self.data['genres'])
        
        # Normalize numerical features
        scaler = MinMaxScaler()
        numerical_features = scaler.fit_transform(
            self.data[['num_pages', 'average_rating', 'num_ratings']]
        )
        
        # Combine all features
        combined_features = np.hstack([genre_features, numerical_features])
        
        # Compute item-item similarity using cosine similarity
        self.item_similarity_matrix = cosine_similarity(combined_features)
        
        end_time = time.time()
        print(f"Collaborative similarity matrix computed in {end_time - start_time:.2f} seconds.")

    def recommend(self, book_id, n=5):
        """
        Generates recommendations using collaborative filtering.

        Args:
            book_id (int): The ID of the book.
            n (int): The number of recommendations to return.

        Returns:
            pandas.DataFrame: A DataFrame of recommended books.
        """
        # Find the index of the book
        try:
            book_index = self.data[self.data['book_id'] == book_id].index[0]
        except IndexError:
            print(f"Book with ID {book_id} not found.")
            return pd.DataFrame()

        # Get collaborative similarity scores
        similarity_scores = list(enumerate(self.item_similarity_matrix[book_index]))
        
        # Sort by similarity
        sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        # Get top n indices, excluding the book itself
        top_indices = [i[0] for i in sorted_scores[1:n+1]]
        
        return self.data.iloc[top_indices]

    def get_similarity_matrix(self):
        """
        Returns the item-item similarity matrix.
        """
        return self.item_similarity_matrix

# --- 5. Utility Functions ---

def display_similarity_matrix_stats(similarity_matrix, title="Similarity Matrix"):
    """
    Displays statistics about the similarity matrix.

    Args:
        similarity_matrix (np.ndarray): The similarity matrix.
        title (str): Title for the statistics.
    """
    print(f"\n{title} Statistics:")
    print(f"  Shape: {similarity_matrix.shape}")
    print(f"  Min similarity: {similarity_matrix.min():.4f}")
    print(f"  Max similarity: {similarity_matrix.max():.4f}")
    print(f"  Mean similarity: {similarity_matrix.mean():.4f}")
    print(f"  Median similarity: {np.median(similarity_matrix):.4f}")
    print(f"  Std deviation: {similarity_matrix.std():.4f}")


def save_similarity_matrix_visualization(similarity_matrix, output_path="similarity_matrix.png", sample_size=50):
    """
    Saves a heatmap visualization of the similarity matrix.

    Args:
        similarity_matrix (np.ndarray): The similarity matrix.
        output_path (str): Path to save the visualization.
        sample_size (int): Size of the sample to visualize (full matrix may be too large).
    """
    if not VISUALIZATION_AVAILABLE:
        print("Matplotlib not available. Skipping visualization.")
        return

    # Sample a subset for visualization
    sample = similarity_matrix[:sample_size, :sample_size]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(sample, cmap='viridis', cbar_kws={'label': 'Similarity Score'})
    plt.title(f'Book Similarity Matrix (Sample: {sample_size}x{sample_size})')
    plt.xlabel('Book Index')
    plt.ylabel('Book Index')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Similarity matrix visualization saved to {output_path}")
    plt.close()


# --- 6. Main Engine Class ---

class BookRecommendationEngine:
    """
    The main interface for the recommendation system.
    
    This class holds a reference to a recommendation strategy and uses it
    to generate recommendations. This makes it easy to switch strategies
    without changing the client code.
    """
    def __init__(self, strategy: RecommendationStrategy):
        """
        Initializes the engine with a specific strategy.

        Args:
            strategy (RecommendationStrategy): An instance of a class that implements
                                               the RecommendationStrategy interface.
        """
        self._strategy = strategy

    @property
    def strategy(self) -> RecommendationStrategy:
        """Gets the current strategy."""
        return self._strategy

    @strategy.setter
    def strategy(self, strategy: RecommendationStrategy):
        """Sets a new strategy."""
        self._strategy = strategy

    def get_recommendations(self, book_id, n=5):
        """
        Delegates the recommendation task to the current strategy.

        Args:
            book_id (int): The ID of the book.
            n (int): The number of recommendations.

        Returns:
            pandas.DataFrame: The recommended books.
        """
        print(f"\nGetting recommendations using {self._strategy.__class__.__name__}...")
        return self._strategy.recommend(book_id, n)
