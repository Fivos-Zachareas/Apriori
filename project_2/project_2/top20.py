import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
import sys

# Configure stdout encoding
sys.stdout.reconfigure(encoding='utf-8')

# 1. Load data from CSV
data = pd.read_csv("marvel.csv", names=['hero', 'comic'])

# Normalize column names
data.columns = [col.strip().lower() for col in data.columns]

# 2. Create a graph with heroes
hero_comics = data.groupby('comic')['hero'].apply(list)

# Create the graph
G = nx.Graph()

# Add edges for each co-appearance of heroes in comics
for heroes in hero_comics:
    for i in range(len(heroes)):
        for j in range(i + 1, len(heroes)):
            G.add_edge(heroes[i], heroes[j])

# Print graph statistics
print(f"Ο γράφος έχει {G.number_of_nodes()} κόμβους και {G.number_of_edges()} ακμές.")

# 3. Calculate PageRank
pagerank_scores = nx.pagerank(G, alpha=0.85)

# 4. Map PageRank scores back to heroes
data['pagerank_score'] = data['hero'].map(pagerank_scores)

# 5. Save results to a new CSV file
data.to_csv("hero_comic_pagerank.csv", index=False)
print("Τα δεδομένα hero-comic-Pagerank αποθηκεύτηκαν στο αρχείο 'hero_comic_pagerank.csv'.")

# 6. Display the top 20 heroes by PageRank score
top_20_pagerank_heroes = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)[:20]
print("Top 20 Heroes by PageRank Score:")
for hero, score in top_20_pagerank_heroes:
    print(f"{hero}: {score}")

# 7. Create a subgraph with the top 20 heroes
top_heroes = [hero for hero, score in top_20_pagerank_heroes]
G_small = G.subgraph(top_heroes)

# 8. Visualize the subgraph (Top 20 heroes)
plt.figure(figsize=(12, 12))
pos = nx.spring_layout(G_small, seed=42)  # Node positions
nx.draw(G_small, pos, with_labels=True, node_size=2000, font_size=10, node_color='lightblue', edge_color='gray')
plt.title('Μικρότερος Γράφος Ηρώων (Top 20 by PageRank)')
plt.show()

# 9. Analyze hero frequencies in comics
# Average number of hero appearances
hero_counts = data['hero'].value_counts()
print(f"Ο μέσος όρος εμφανίσεων ηρώων: {hero_counts.mean()} εμφανίσεις ανά ήρωα.")

# Comic with the most hero appearances
comic_counts = data['comic'].value_counts()
most_hero_comic = comic_counts.idxmax()
print(f"Το κόμικ με τις περισσότερες εμφανίσεις ηρώων είναι το: {most_hero_comic}")

# 10. Association Rule Mining (Apriori)
# Drop the 'pagerank_score' column for association rule mining
data_for_rules = data.drop(columns=['pagerank_score'])

# Create a pivot table with comics as rows and heroes as columns
comic_matrix = data_for_rules.pivot_table(index='comic', columns='hero', aggfunc=lambda x: 1, fill_value=0)

# Ensure the pivot table is a DataFrame
if isinstance(comic_matrix, pd.Series):
    comic_matrix = comic_matrix.to_frame()

# Convert to boolean (required for Apriori)
comic_matrix = comic_matrix.astype(bool)

# Apply Apriori algorithm to find frequent itemsets
frequent_itemsets = apriori(comic_matrix, min_support=0.01, use_colnames=True)
print(f"Αριθμός συχνών προτύπων: {len(frequent_itemsets)}")

# Extract association rules
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)

# Filter rules to ensure antecedents and consequents are only heroes
rules = rules[
    rules['antecedents'].apply(lambda x: all(isinstance(item, str) for item in x)) &
    rules['consequents'].apply(lambda x: all(isinstance(item, str) for item in x))
]

# Filter rules to ensure antecedents or consequents have at least two items
rules = rules[
    rules['antecedents'].apply(lambda x: len(x) >= 1) &
    rules['consequents'].apply(lambda x: len(x) >= 1)
]

# Print the first few rules
print("Association Rules Between Heroes:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head())

# Save the rules to a CSV file
if len(rules) > 0:
    rules.to_csv("association_rules.csv", index=False)
    print("Οι κανόνες συσχέτισης αποθηκεύτηκαν στο αρχείο 'association_rules.csv'.")

# 11. Visualize the top 20 heroes by appearance count
plt.figure(figsize=(10, 6))
hero_counts.head(20).plot(kind='bar', color='skyblue')
plt.title('Πρώτοι 20 ήρωες με τις περισσότερες εμφανίσεις')
plt.ylabel('Αριθμός εμφανίσεων')
plt.show()