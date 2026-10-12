# Bangla fake-news model: TF-IDF (word uni+bigrams) + regularised logistic regression (glmnet)
# Pure R, no Python needed. Label convention: 1 = fake, 0 = real.
suppressPackageStartupMessages({ library(Matrix); library(glmnet) })

clean_text <- function(x) {
  x <- as.character(x); x[is.na(x)] <- ""; x <- enc2utf8(x)
  x <- tolower(x)
  x <- gsub("https?://\\S+|www\\.\\S+", " ", x, perl = TRUE)
  x <- gsub("[^\\p{L}\\p{M}\\p{N}]+", " ", x, perl = TRUE)   # keeps Bangla letters + vowel signs
  trimws(gsub("\\s+", " ", x, perl = TRUE))
}

tokenize <- function(x) {
  lapply(strsplit(clean_text(x), " ", fixed = TRUE), function(w) {
    w <- w[nchar(w) >= 2]
    if (length(w) > 1) c(w, paste(w[-length(w)], w[-1])) else w   # unigrams + bigrams
  })
}

normalize_labels <- function(x) {
  x <- tolower(trimws(as.character(x)))
  out <- rep(NA_integer_, length(x))
  out[x %in% c("1", "fake", "false", "misinformation", "rumor", "clickbait")] <- 1L
  out[x %in% c("0", "real", "true", "reliable", "non-fake")] <- 0L
  out
}

# Accepts either (text, label) or (headline, description, label)
prepare_data <- function(d) {
  names(d) <- tolower(trimws(names(d)))
  if (all(c("headline", "description") %in% names(d))) {
    d$text <- paste(d$headline, "।", d$description)
  } else if (!"text" %in% names(d)) {
    stop("CSV needs either 'text' + 'label' columns, or 'headline' + 'description' + 'label'.")
  }
  if (!"label" %in% names(d)) stop("CSV needs a 'label' column (1/0 or Fake/Real).")
  d <- data.frame(text = as.character(d$text), label = normalize_labels(d$label),
                  stringsAsFactors = FALSE)
  d <- d[!is.na(d$label) & nzchar(trimws(d$text)), ]
  d <- d[!duplicated(d$text), ]
  if (nrow(d) < 30 || length(unique(d$label)) < 2)
    stop("Need at least 30 usable rows containing both fake and real examples.")
  d
}

make_dtm <- function(tok, vocab, idf) {
  ids <- rep(seq_along(tok), lengths(tok))
  j <- match(unlist(tok, use.names = FALSE), vocab)
  keep <- !is.na(j)
  m <- sparseMatrix(i = ids[keep], j = j[keep], x = 1,
                    dims = c(length(tok), length(vocab)), dimnames = list(NULL, vocab))
  m@x <- 1 + log(m@x)                       # sublinear tf
  m <- m %*% Diagonal(x = idf)              # idf weighting
  rs <- sqrt(rowSums(m^2)); rs[rs == 0] <- 1
  Diagonal(x = 1 / rs) %*% m                # L2 normalise
}

train_model <- function(d, min_df = 2, alpha = 0, seed = 42) {
  tok <- tokenize(d$text)
  df <- table(unlist(lapply(tok, unique), use.names = FALSE))
  vocab <- names(df[df >= min_df])
  idf <- log((1 + length(tok)) / (1 + as.numeric(df[vocab]))) + 1
  X <- make_dtm(tok, vocab, idf)
  set.seed(seed)
  cv <- cv.glmnet(X, d$label, family = "binomial", alpha = alpha, nfolds = 5,
                  type.measure = "class")
  list(glmnet = cv, vocab = vocab, idf = idf, n = nrow(d),
       n_fake = sum(d$label == 1), n_real = sum(d$label == 0))
}

predict_news <- function(model, text, top_n = 8) {
  tok <- tokenize(text)
  if (length(tok[[1]]) < 3) return(list(error = "Text too short. Paste a headline plus a few sentences."))
  X <- make_dtm(tok, model$vocab, model$idf)
  if (sum(X != 0) == 0) return(list(error = "No words matched the training vocabulary."))
  p_fake <- as.numeric(predict(model$glmnet, X, s = "lambda.min", type = "response"))
  b <- as.matrix(coef(model$glmnet, s = "lambda.min"))[-1, 1]
  contrib <- as.numeric(X[1, ]) * b
  names(contrib) <- model$vocab
  contrib <- contrib[contrib != 0]
  list(p_fake = p_fake, label = if (p_fake >= 0.5) "FAKE" else "REAL",
       matched = sum(X != 0),
       fake_terms = head(sort(contrib[contrib > 0], decreasing = TRUE), top_n),
       real_terms = head(sort(contrib[contrib < 0]), top_n), error = NULL)
}

evaluate_model <- function(d, seed = 2026) {
  set.seed(seed)
  test <- unlist(lapply(0:1, function(l) { ids <- which(d$label == l); sample(ids, floor(.2 * length(ids))) }))
  m <- train_model(d[-test, ])
  te <- d[test, ]
  p <- vapply(te$text, function(t) { r <- predict_news(m, t); if (is.null(r$error)) as.integer(r$label == "FAKE") else NA_integer_ }, 1L)
  ok <- !is.na(p); truth <- te$label[ok]; p <- p[ok]
  cm <- table(Actual = factor(c("Real", "Fake")[truth + 1], levels = c("Real", "Fake")),
              Predicted = factor(c("Real", "Fake")[p + 1], levels = c("Real", "Fake")))
  prec <- cm["Fake", "Fake"] / sum(cm[, "Fake"]); rec <- cm["Fake", "Fake"] / sum(cm["Fake", ])
  list(n = length(truth), acc = sum(diag(cm)) / sum(cm), prec = prec, rec = rec,
       f1 = 2 * prec * rec / (prec + rec), cm = cm)
}
