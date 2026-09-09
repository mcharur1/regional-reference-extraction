library(tidyverse)

# Filter out NAs and restrict word count range (e.g., 0 to 3,000 words for readability)
p1 <- speech_data %>%
  filter(!is.na(word_count), word_count <= 3000) %>%
  ggplot(aes(x = word_count, color = country)) +
  geom_freqpoly(binwidth = 25, linewidth = 0.8, alpha = 0.85) +
  scale_y_continuous(labels = scales::comma) +
  scale_x_continuous(labels = scales::comma, breaks = seq(0, 3000, 500)) +
  scale_color_brewer(palette = "Set1") + # or scale_color_viridis_d()
  labs(
    title = "Distribution of Speech Lengths by Country",
    subtitle = "Number of speeches per 25-word interval",
    x = "Word Count per Speech",
    y = "Number of Speeches",
    color = "Country"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold")
  )

print(p1)
