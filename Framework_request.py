# Required libraries
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS
import streamlit as st

# For nicer plots
sns.set(style="whitegrid")

# 1. Load the metadata.csv file (assuming you have downloaded it locally)
metadata_path = "metadata.csv"
df = pd.read_csv(metadata_path, low_memory=False)  # low_memory=False to avoid dtype warnings

# 2. Inspect first few rows
st.write("### First few rows of metadata")
st.write(df.head())

# 3. Dimensions (rows, columns)
n_rows, n_cols = df.shape
print(f"Shape of DataFrame: {n_rows} rows, {n_cols} columns")

# 4. Data types of each column
print("\nColumn data types:")
print(df.dtypes)

# 5. Check for missing values (per column)
print("\nMissing values per column:")
print(df.isna().sum().sort_values(ascending=False).head(20))

# 6. Basic statistics for numerical columns
print("\nDescriptive statistics for numeric columns:")
print(df.describe())

# Make a copy for cleaning
df_clean = df.copy()

# 1. Handling columns with many missing values
# For example: if a column has > 80% missing, you might drop it
threshold = 0.8
too_many_na = df_clean.columns[df_clean.isna().mean() > threshold].tolist()
print("Columns with more than 80% missing:", too_many_na)

# Drop those columns (optional)
df_clean = df_clean.drop(columns=too_many_na)

# 2. For other columns, decide whether to drop rows or fill
# Example: drop rows missing publish_time or title (critical fields)
df_clean = df_clean.dropna(subset=["publish_time", "title"])

# For less critical columns (e.g. abstract), fill with empty string
df_clean["abstract"] = df_clean["abstract"].fillna("")

# 3. Convert date / time fields
# The `publish_time` column often has year-month-day, or sometimes only year.
df_clean["publish_time"] = pd.to_datetime(df_clean["publish_time"], errors="coerce")

# If publish_time has many nulls after coercion, drop or fill them
df_clean = df_clean.dropna(subset=["publish_time"])

# 4. Create a new column: publication year
df_clean["pub_year"] = df_clean["publish_time"].dt.year

# 5. Additional derived fields (example: title word count)
df_clean["title_word_count"] = df_clean["title"].apply(lambda t: len(str(t).split()))

print("\nAfter cleaning, shape:", df_clean.shape)
print("Some columns and sample rows:")
print(df_clean[["cord_uid", "title", "pub_year", "title_word_count"]].head())

# 1. Count of papers by publication year
papers_per_year = df_clean["pub_year"].value_counts().sort_index()
print("\nPapers per year:")
print(papers_per_year)

# 2. Top journals publishing COVID‑19 research
# Many entries might have a `journal` column; count top ones
top_journals = df_clean["journal"].value_counts().head(15)
print("\nTop journals by count:")
print(top_journals)

# 3. Word frequencies in titles (simple)
from collections import Counter
import re

title_words = Counter()
for t in df_clean["title"]:
    # Basic tokenization: split on non-word characters
    words = re.findall(r"\b\w+\b", str(t).lower())
    for w in words:
        if w not in STOPWORDS and len(w) > 2:
            title_words[w] += 1

top_title_words = title_words.most_common(30)
print("\nTop words in titles:")
print(top_title_words)

# 1. Publications over time (line plot)
plt.figure(figsize=(10, 5))
papers_per_year.plot(kind="line", marker="o")
plt.title("Number of Papers per Year (CORD‑19 metadata)")
plt.xlabel("Year")
plt.ylabel("Count of papers")
plt.xticks(papers_per_year.index, rotation=45)
plt.tight_layout()
plt.show()

# 2. Bar chart of top journals
plt.figure(figsize=(10, 5))
top_journals.plot(kind="bar")
plt.title("Top Journals Publishing COVID‑19 Research")
plt.xlabel("Journal")
plt.ylabel("Number of papers")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# 3. Word cloud of paper titles
wc = WordCloud(width=800, height=400, background_color="white", stopwords=STOPWORDS)
wc.generate_from_frequencies(dict(top_title_words))

plt.figure(figsize=(12, 6))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud: Most Frequent Words in Titles")
plt.show()

# 4. Distribution of paper counts by source (source_x column)
# source_x may contain multiple sources separated by semicolons
# We can explode into multiple rows
df_sources = df_clean.copy()
df_sources["source_x_list"] = df_sources["source_x"].fillna("").apply(lambda s: s.split(";"))
df_exploded = df_sources.explode("source_x_list")
source_counts = df_exploded["source_x_list"].value_counts().head(10)

plt.figure(figsize=(8, 5))
source_counts.plot(kind="bar", color="skyblue")
plt.title("Top Sources of Papers (source_x)")
plt.xlabel("Source")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(df_clean["title_word_count"], bins=30)
plt.title("Distribution of Title Word Count")
plt.xlabel("Title Word Count")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df_clean, x="pub_year", y="title_word_count", alpha=0.3)
plt.title("Title Word Count vs Publication Year")
plt.xlabel("Publication Year")
plt.ylabel("Title Word Count")
plt.show()
