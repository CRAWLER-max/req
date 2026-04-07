library(tm)
library(topicmodels)

# 1. Load
files <- list.files(pattern="*.txt")
text <- lapply(files, readLines)

# 2. Clean
corpus <- Corpus(VectorSource(text))

corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, removePunctuation)
corpus <- tm_map(corpus, removeWords, stopwords("english"))

# 3. Model (LDA)
dtm <- DocumentTermMatrix(corpus)
lda_model <- LDA(dtm, k=3)

# 4. Result (Evaluation)
topics <- terms(lda_model, 5)
print(topics)

# 5. Plot (simple visualization)
barplot(table(topics(lda_model)),
        col="blue",
        main="Topic Distribution")
