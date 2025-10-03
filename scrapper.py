from youtube_comment_downloader import YoutubeCommentDownloader
import pandas as pd
import re
import random

# ---------- 25 Keywords ----------
keywords = [
    "kya","hai","nahi","karna","kidda","hanji","thik","vadiya","si","hoya",
    "lagda","chal","jald","yaar","bhai","awesome","cool","lol","omg","seriously",
    "kyaaaaaaa","haiiiiiii","nice","please","sorry"
]
pattern = re.compile("|".join(keywords), re.IGNORECASE)

# ---------- Video URLs ----------
video_urls = [
    "1ST YOUTUBE LINK",   # replace with actual
    "2ND YOUTUBE LINK",  # replace with actual
]

# ---------- Scraping & Filtering ----------
downloader = YoutubeCommentDownloader()
filtered_comments = []

# Per-video limits
limits = [25,15,10]

for url, limit in zip(video_urls, limits):
    print(f"Scraping comments from {url} ...")
    try:
        # Collect ALL keyword-matching comments
        all_comments = []
        for c in downloader.get_comments_from_url(url):
            text = c['text']
            if pattern.search(text):
                all_comments.append(text)

        print(f"✅ Found {len(all_comments)} keyword-matching comments in {url}")

        # Randomly pick 'limit' comments if enough exist
        if len(all_comments) >= limit:
            selected = random.sample(all_comments, limit)
        else:
            print(f"⚠️ Only {len(all_comments)} available, taking all instead of {limit}")
            selected = all_comments

        # Save also with source info
        for comment in selected:
            filtered_comments.append({"video_url": url, "text": comment})

    except Exception as e:
        print(f"❌ Error scraping {url}: {e}")
        continue

# ---------- Shuffle final dataset ----------
random.shuffle(filtered_comments)

# ---------- Save CSV ----------
df = pd.DataFrame(filtered_comments)
df.to_csv("SCRAPED.csv", index=False)
print(f"✅ Saved {len(df)} filtered comments to SCRAPED.csv")
