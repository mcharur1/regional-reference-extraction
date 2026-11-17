x <- readRDS("data/usa_full_corpus.rds")
fix <- function(s) { bad <- !validUTF8(s); s[bad] <- iconv(s[bad], "CP1252", "UTF-8", sub = ""); s }
for (col in names(x)) if (is.character(x[[col]])) x[[col]] <- fix(x[[col]])
saveRDS(x, "data/usa_full_corpus_utf8.rds")
cat("done\n")