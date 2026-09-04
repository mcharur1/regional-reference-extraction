library(tidyverse)

links <- c(
  AUS = "https://www.dropbox.com/scl/fi/lk2620uj9sl2yo4a5td3c/aus_ident_speech.rds?rlkey=2l6x0zf0npx04npdr8sk1iwls&st=bkza41r6&dl=1",
  CAN = "https://www.dropbox.com/scl/fi/vmqsu5gdwl7c9krbwkezf/can_ident_speech.rds?rlkey=i2sr3yp3ucztgpxuoqc9jc7ox&st=d4oew0l0&dl=1",
  CHE = "https://www.dropbox.com/scl/fi/m4rzdbqeifgtwqxxgl39l/che_ident_speech.rds?rlkey=5838dd3wqdemqnzg6je73pmtz&st=c3z6jc3q&dl=1",
  ESP = "https://www.dropbox.com/scl/fi/mjybxlsqpzguezmhcve0e/esp_ident_speech.rds?rlkey=azp01oia17m4tqkh8yzzxk0zf&st=cma8ljbb&dl=1",
  MEX = "https://www.dropbox.com/scl/fi/u1dvz81c4k8jexn8h5u07/mex_ident_speech.rds?rlkey=2cs1wvjkgjrfxtjj8jrnmufw1&st=b1onjv4a&dl=1",
  POR = "https://www.dropbox.com/scl/fi/njx1z7gnef28yifyb3uvn/por_ident_speech.rds?rlkey=9vvq4jqrkn9fu6shqdbvgz6yb&st=kzdw1957&dl=1",
  TUR = "https://www.dropbox.com/scl/fi/qe1xfrhmc907wjcdkdop3/tur_ident_speech.rds?rlkey=uy9vyf9z7aa7kzzua40h5ohgp&st=2akdswj6&dl=1",
  USA = "https://www.dropbox.com/scl/fi/xb3fptnimitxyppn70fqq/usa_ident_speech.rds?rlkey=94qjkrje8mne7krckn7ovyqvz&st=jog7ciq3&dl=1"
)

speeches_filtered <- imap_dfr(links, function(url, country_code) {
  cat("Checking", country_code, "...\n")
  
  tmp <- tempfile(fileext = ".rds")
  on.exit(if (file.exists(tmp)) unlink(tmp))
  
  download.file(url, destfile = tmp, mode = "wb", quiet = TRUE)
  
  df <- readRDS(tmp)
  
  # Identify speech ID and text column dynamically
  text_col <- if ("text" %in% names(df)) "text" else if ("speech" %in% names(df)) "speech" else names(df)[1]
  id_col   <- if ("speech_id" %in% names(df)) "speech_id" else if ("id" %in% names(df)) "id" else names(df)[1]
  
  df %>%
    mutate(
      speech_id = as.character(!!sym(id_col)),
      country   = country_code,
      text      = as.character(!!sym(text_col)),
      word_count = str_count(text, "\\w+")
    ) %>%
    # Filter for NA, 0, or 1 word count
    filter(is.na(word_count) | word_count <= 1) %>%
    # Select only speech ID, country, text, and word count
    select(speech_id, country, text, word_count)
})

# Save output to CSV
write_csv(speeches_filtered, "speeches_na_0_1_words.csv")

cat("\nFinished! Saved", nrow(speeches_filtered), "rows to 'speeches_na_0_1_words.csv'\n")
