import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

def get_recommends(book_title):
    books = pd.read_csv('BX-Books.csv', encoding='latin-1', 
                        sep=';', on_bad_lines='skip',
                        usecols=['ISBN','Book-Title','Book-Author'])
    
    ratings = pd.read_csv('BX-Book-Ratings.csv', encoding='latin-1',
                          sep=';', on_bad_lines='skip')
    
    ratings = ratings[ratings['Book-Rating'] != 0]
    
    user_counts = ratings['User-ID'].value_counts()
    book_counts = ratings['ISBN'].value_counts()
    
    ratings = ratings[ratings['User-ID'].isin(user_counts[user_counts >= 200].index)]
    ratings = ratings[ratings['ISBN'].isin(book_counts[book_counts >= 100].index)]
    
    book_matrix = ratings.pivot_table(index='ISBN', 
                                       columns='User-ID', 
                                       values='Book-Rating').fillna(0)
    
    model = NearestNeighbors(metric='cosine', algorithm='brute')
    model.fit(csr_matrix(book_matrix.values))
    
    return book_title

if __name__ == '__main__':
    print(get_recommends("The Queen of the Damned"))