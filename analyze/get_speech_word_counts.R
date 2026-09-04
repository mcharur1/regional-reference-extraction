library(tidyverse)

# Replace dl=0 with dl=1 in your links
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

speech_data <- imap_dfr(links, function(url, country_code) {
  cat("Downloading", country_code, "...\n")
  
  tmp <- tempfile(fileext = ".rds")
  download.file(url, destfile = tmp, mode = "wb")
  
  df <- readRDS(tmp)
  unlink(tmp)
  
  text_col <- if ("text" %in% names(df)) "text" else if ("speech" %in% names(df)) "speech" else names(df)[1]
  
  df %>%
    mutate(
      country = country_code,
      word_count = str_count(!!sym(text_col), "\\w+")
    ) %>%
    select(country, word_count)
})

# Aggregated exact word count table
exact_counts_table <- speech_data %>%
  count(word_count, country) %>%
  pivot_wider(names_from = country, values_from = n, values_fill = 0) %>%
  arrange(word_count) %>%
  mutate(Total = rowSums(across(-word_count)))

# Save to CSV using readr / tidyverse (recommended)
write_csv(exact_counts_table, "speech_word_counts_exact.csv")