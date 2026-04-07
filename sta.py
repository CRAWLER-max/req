library(tm)
library(wordcloud)
library(RColorBrewer)
library(syuzhet)

# 1. Load
data <- read.csv("file.csv")

# 2. Clean
data <- data[!is.na(data$text) & data$text != "Not Applicable", ]

text <- iconv(data$text, to="utf-8")
corpus <- Corpus(VectorSource(text))

corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, removePunctuation)
corpus <- tm_map(corpus, removeNumbers)
corpus <- tm_map(corpus, removeWords, stopwords("english"))

# 3. WORD FREQUENCY (for wordcloud)
tdm <- TermDocumentMatrix(corpus)
m <- as.matrix(tdm)

freq <- rowSums(m)
freq <- sort(freq, decreasing=TRUE)

# 4. WORDCLOUD
wordcloud(names(freq), freq,
          max.words=100,
          col=brewer.pal(8,"Dark2"))

# 5. SENTIMENT MODEL
tweets <- sapply(corpus, as.character)
sentiment <- get_nrc_sentiment(tweets)

# 6. RESULT (Evaluation)
print(head(sentiment))

# 7. PLOT
barplot(colSums(sentiment),
        col=rainbow(10),
        main="Sentiment Analysis",
        ylab="Count")
