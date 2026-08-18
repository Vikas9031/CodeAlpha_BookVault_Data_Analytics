import re
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

print("=" * 70)
print("BOOKVAULT DATA ANALYTICS: TASK 1 (SCRAPING) + TASK 2 (EDA) + TASK 3 (VIZ)")
print("=" * 70)

# =====================================================================
# 1. TASK 1: WEB SCRAPING (Extracting Data from Public Web Pages)
# =====================================================================
print("\n--- [TASK 1: WEB SCRAPING] Scraping data from Books to Scrape ---")

BASE_URL = "http://books.toscrape.com/catalogue/page-{}.html"
rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}

scraped_data = []
pages_to_scrape = 3  # Scrape first 3 pages (60 books total)

for page in range(1, pages_to_scrape + 1):
    url = BASE_URL.format(page)
    response = requests.get(url)
    
    if response.status_code == 200:
        soup = BeautifulSoup(response.content, "html.parser")
        books = soup.find_all("article", class_="product_pod")
        
        for book in books:
            # 1. Extract Title
            title = book.h3.a["title"]
            
            # 2. Extract Price (Clean currency symbols)
            price_text = book.find("p", class_="price_color").text
            price = float(re.sub(r"[^\d.]", "", price_text))
            
            # 3. Extract Star Rating
            rating_class = book.find("p", class_="star-rating")["class"]
            rating_word = [c for c in rating_class if c != "star-rating"][0]
            rating = rating_map.get(rating_word, 0)
            
            # 4. Extract Stock Availability
            availability = book.find("p", class_="instock availability").text.strip()
            in_stock = 1 if "In stock" in availability else 0
            
            scraped_data.append({
                "Title": title,
                "Price_GBP": price,
                "Star_Rating": rating,
                "In_Stock": in_stock
            })

df = pd.DataFrame(scraped_data)

# Inject simulated category & sales volume to enrich our analysis
categories = ["Fiction", "Non-Fiction", "Science", "History", "Children"]
np.random.seed(42)
df["Category"] = np.random.choice(categories, size=len(df), p=[0.3, 0.25, 0.2, 0.15, 0.1])
df["Units_Sold"] = np.random.randint(10, 150, size=len(df))
df["Total_Revenue"] = df["Price_GBP"] * df["Units_Sold"]

# Save scraped dataset locally
df.to_csv("scraped_books_data.csv", index=False)
print(f"✓ Successfully scraped {len(df)} records and saved to 'scraped_books_data.csv'.")


# =====================================================================
# 2. TASK 2: EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================================
print("\n--- [TASK 2: EDA] 1. First 5 Rows of Scraped Data ---")
print(df.head())

print("\n--- [TASK 2: EDA] 2. Dataset Structure & Data Types ---")
print(df.info())

print("\n--- [TASK 2: EDA] 3. Descriptive Statistics ---")
print(df.describe().T[["mean", "std", "min", "50%", "max"]])

print("\n--- [TASK 2: EDA] 4. Category-Wise Summary ---")
category_summary = (
    df.groupby("Category")
    .agg(
        Total_Revenue=("Total_Revenue", "sum"),
        Avg_Price=("Price_GBP", "mean"),
        Avg_Rating=("Star_Rating", "mean"),
        Total_Units=("Units_Sold", "sum")
    )
    .reset_index()
)
print(category_summary)


# =====================================================================
# 3. TASK 3: DATA VISUALIZATION
# =====================================================================
print("\n--- [TASK 3: DATA VISUALIZATION] Generating Visual Plots ---")

# Figure 1: Total Revenue by Book Category
plt.figure(figsize=(9, 5))
sns.barplot(
    data=category_summary.sort_values(by="Total_Revenue", ascending=False),
    x="Category",
    y="Total_Revenue",
    palette="Blues_r"
)
plt.title("Total Revenue by Book Category", fontsize=14, weight="bold")
plt.xlabel("Category", fontsize=11)
plt.ylabel("Revenue (£)", fontsize=11)
plt.tight_layout()
plt.show()

# Figure 2: Price Distribution (Histogram & KDE)
plt.figure(figsize=(9, 5))
sns.histplot(df["Price_GBP"], bins=15, kde=True, color="teal")
plt.title("Distribution of Book Prices (£)", fontsize=14, weight="bold")
plt.xlabel("Price (£)", fontsize=11)
plt.ylabel("Frequency", fontsize=11)
plt.tight_layout()
plt.show()

# Figure 3: Star Rating Count Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Star_Rating", palette="viridis")
plt.title("Distribution of Customer Star Ratings", fontsize=14, weight="bold")
plt.xlabel("Star Rating (1 to 5)", fontsize=11)
plt.ylabel("Number of Books", fontsize=11)
plt.tight_layout()
plt.show()

# Figure 4: Numerical Feature Correlation Heatmap
plt.figure(figsize=(7, 5))
numeric_cols = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_cols.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap of Scraped Features", fontsize=14, weight="bold")
plt.tight_layout()
plt.show()

print("\n✓ Project execution complete. All 3 tasks executed successfully!")