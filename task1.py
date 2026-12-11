# Task 1: Load and understand the recommendation dataset
from project_utils import load_dataset, choose_text_columns

df, source_file = load_dataset()
title_col, description_col, genre_col = choose_text_columns(df)

print("DATA FILE:", source_file)
print("DATASET SHAPE:", df.shape)
print("\nCOLUMNS:")
print(df.columns.tolist())
print("\nFIRST FIVE ROWS:")
print(df.head().to_string(index=False))
print("\nDATA TYPES AND NON-NULL COUNTS:")
print(df.info())
print("\nMISSING VALUES:")
print(df.isna().sum())
print("\nTEXT COLUMNS USED:")
print("Item identifier:", title_col)
print("Description:", description_col)
print("Genre:", genre_col if genre_col else "Not available")
