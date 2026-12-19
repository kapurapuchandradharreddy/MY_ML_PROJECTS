#importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

print("Libraries imported successfully!")

#  Loading dataset
df = pd.read_csv("netflix_titles.csv")
print("\nDataset loaded successfully!")

print("\nFirst 5 records:")
print(df.head())

print("\nLast 5 records:")
print(df.tail())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

#  Data Quality Analysis

print("\nMissing Values:")
print(df.isnull().sum())

print("\nMissing Values Percentage:")
missing_percentage = (df.isnull().sum() / len(df)) * 100
print(missing_percentage.sort_values(ascending=False))

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nUnique Values in Each Column:")
for column in df.columns:
    print(column, ":", df[column].nunique())


print("\nData Types:")
print(df.dtypes)

plt.figure(figsize=(12, 6))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values in Netflix Dataset")
plt.show()

#Data Cleaning

# Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Fill missing values in categorical columns

df['director'] = df['director'].fillna('Unknown')
df['cast'] = df['cast'].fillna('Unknown')
df['country'] = df['country'].fillna('Unknown')
df['rating'] = df['rating'].fillna(df['rating'].mode()[0])
df['date_added'] = df['date_added'].fillna('Not Available')
df['duration'] = df['duration'].fillna('Not Available')

# Check duplicates before removal
print("\nDuplicates Before Cleaning:")
print(df.duplicated().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)
print("\nDuplicates After Cleaning:")
print(df.duplicated().sum())


# Convert date_added into datetime
df['date_added'] = pd.to_datetime(
    df['date_added'],
    errors='coerce',
    format='mixed'
)
print("\nDate Column Data Type:")
print(df['date_added'].dtype)


print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
print("\nDataset Information After Cleaning:")
df.info()
print("\nFinal Dataset Shape:")
print(df.shape)

df.to_csv("netflix_cleaned.csv", index=False)
print("\nCleaned dataset saved successfully!")

#Univariate Analysis
# Movie vs TV Show count
print("\nContent Type Distribution:")
print(df['type'].value_counts())


plt.figure(figsize=(8, 5))
sns.countplot(data=df, x='type')
plt.title("Movies vs TV Shows on Netflix")
plt.xlabel("Content Type")
plt.ylabel("Number of Titles")
plt.savefig("images/01_content_type_distribution.png",
            dpi=300, bbox_inches='tight')
plt.show()
plt.close()

print("\nContent Ratings Distribution:")
print(df['rating'].value_counts())
plt.figure(figsize=(12, 6))
sns.countplot(
    data=df,
    y='rating',
    order=df['rating'].value_counts().index
)
plt.title("Distribution of Netflix Content Ratings")
plt.xlabel("Number of Titles")
plt.ylabel("Rating")
plt.savefig("images/02_content_ratings.png",
            dpi=300, bbox_inches='tight')
plt.show()
plt.close()

print("\nTop 10 Countries:")
print(df['country'].value_counts().head(10))

top_countries = df['country'].value_counts().head(10)
plt.figure(figsize=(12, 6))
sns.barplot(
    x=top_countries.values,
    y=top_countries.index
)
plt.title("Top 10 Countries by Netflix Titles")
plt.xlabel("Number of Titles")
plt.ylabel("Country")
plt.savefig("images/03_top_10_countries.png",
            dpi=300, bbox_inches='tight')
plt.show()
plt.close()

print("\nTop 10 Release Years:")
print(df['release_year'].value_counts().head(10))

plt.figure(figsize=(12, 6))
plt.hist(df['release_year'], bins=30)
plt.title("Distribution of Netflix Content by Release Year")
plt.xlabel("Release Year")
plt.ylabel("Number of Titles")
plt.savefig("images/04_release_years.png",
            dpi=300, bbox_inches='tight')
plt.show()

content_count = df['type'].value_counts()
plt.figure(figsize=(7, 7))
plt.pie(
    content_count,
    labels=content_count.index,
    autopct='%1.1f%%',
    startangle=90
)
plt.title("Percentage of Movies and TV Shows")
plt.savefig("images/05_content_type_pie.png",
            dpi=300, bbox_inches='tight')
plt.show()
plt.close()

plt.figure(figsize=(10, 5))
sns.histplot(
    movies['duration_minutes'].dropna(),
    bins=30,
    kde=True
)
plt.title("Distribution of Movie Durations")
plt.xlabel("Duration in Minutes")
plt.ylabel("Number of Movies")
plt.savefig("images/06_movie_durations.png",
            dpi=300, bbox_inches='tight')
plt.show()
plt.close()