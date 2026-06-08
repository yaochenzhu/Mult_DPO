import os
import re
import json
import regex
import pickle

import datetime
from time import sleep

import hashlib
import numpy as np

from collections import defaultdict
from editdistance import eval as distance

def del_parentheses(text):
    pattern = r"\([^()]*\)"
    return re.sub(pattern, "", text.strip())

def del_space(text):
    pattern = r"\s+"
    return re.sub(pattern, " ", text.strip()).strip()

def del_numbering(text):
    pattern = r"^\d+\s*[\.\)、\-\—\–]\s*"
    return re.sub(pattern, "", text.strip()).strip()

def del_format(text):
    text = text.strip()
    # Repeatedly remove all *, _, -, # from both ends (to handle nesting)
    while True:
        new_text = re.sub(r'^([\*\_\-\#]+)', '', text).strip()
        new_text = re.sub(r'([\*\_\-\#]+)$', '', new_text).strip()

        new_text = re.sub(
            r'^(?:[\*\_\-\#]+\s+|(?:\d+\s*[\.\)、\-\—\–]\s+))', '', new_text
        ).strip()
    
        # Remove leading '#' with or without spaces after it
        new_text = re.sub(r'^#+\s*', '', new_text)

        if new_text == text:
            break
        text = new_text
    return text

def remove_quotes(s):
    if (s.startswith('"') and s.endswith('"')) \
        or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s

def process_rec_raw(item, raw_rec_field, rec_field):
    rec_list_raw = item[raw_rec_field]
    rec_list_raw = re.sub(r'\n+', '\n', rec_list_raw)
    
    # Split by newline and strip each line to remove leading/trailing whitespace
    lines = [line.strip() for line in rec_list_raw.strip().split('\n') if line.strip()]
        
    try:
        pattern = r"(.+?)\s+\((\d{4})\)"
        
        rec_list = []
        for line in lines:
            line = remove_quotes(del_format(del_space(line)))
            match = re.match(pattern, line)
            if match:
                movie_name = match.group(1)
                new_movie_name = remove_quotes(del_format(del_space(del_parentheses(movie_name.strip()))))
                while new_movie_name != movie_name:
                    movie_name = new_movie_name
                    new_movie_name = remove_quotes(del_format(del_space(del_parentheses(movie_name.strip()))))
                    
                year = int(match.group(2))
                rec_list.append((movie_name, year))
        item[rec_field] = rec_list
        error = False
    except:
        item[rec_field] = []
        print("error")
        error = True
    return error, item


# Function to perform a sanity check
def find_top_bottom_similar_movies_title(movie_name, similarity_matrix, row_id2name, col_id2name, K=10):
    # Find the row index for the given movie name
    try:
        target_index = list(row_id2name.values()).index(movie_name)
    except ValueError:
        print(f"Movie '{movie_name}' not found in the rec_catalog.")
        return

    # Get the similarity scores for the target movie
    target_similarity_scores = similarity_matrix[target_index]

    # Sort the scores and get the indices
    sorted_indices = np.argsort(target_similarity_scores)

    # Get top 5 and bottom 5 indices
    top_5_indices = sorted_indices[-K:][::-1]
    bottom_5_indices = sorted_indices[:K]

    # Print the top 5 similar movies
    print(f"Top 5 similar movies to '{movie_name}':")
    for idx in top_5_indices:
        similar_movie_name = col_id2name[idx]
        score = target_similarity_scores[idx]
        print(f"{similar_movie_name}: {score:.4f}")

    # Print the bottom 5 similar movies
    print(f"\nBottom 5 similar movies to '{movie_name}':")
    for idx in bottom_5_indices:
        similar_movie_name = col_id2name[idx]
        score = target_similarity_scores[idx]
        print(f"{similar_movie_name}: {score:.4f}")


# Function to perform a sanity check
def find_top_bottom_similar_movies_conv(i, test_data_with_rec_filtered, similarity_matrix, col_id2name, K=10):
    # Get the similarity scores for the target movie
    target_similarity_scores = similarity_matrix[i]

    # Sort the scores and get the indices
    sorted_indices = np.argsort(target_similarity_scores)

    # Get top 5 and bottom 5 indices
    top_5_indices = sorted_indices[-K:][::-1]
    bottom_5_indices = sorted_indices[:K]

    item  = test_data_with_rec_filtered[i]
    conv = "\n".join([": ".join(rnd) for rnd in item['context_raw']])

    groundtruth = item["groundtruth"]
    print(f"groundtruth: {groundtruth}")
    
    # Print the top 5 similar movies
    print(f"Top 5 similar movies to '{conv}':")
    for idx in top_5_indices:
        similar_movie_name = col_id2name[idx]
        score = target_similarity_scores[idx]
        print(f"{similar_movie_name}: {score:.4f}")

    # Print the bottom 5 similar movies
    print(f"\nBottom 5 similar movies to '{conv}':")
    for idx in bottom_5_indices:
        similar_movie_name = col_id2name[idx]
        score = target_similarity_scores[idx]
        print(f"{similar_movie_name}: {score:.4f}")