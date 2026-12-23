from collect import collect

EXTRA = [
    (53, "Arla vanilla yoghurt", 2),
    (57, "Yoggi", 4),
    (56, "Valio yoghurt", 2),
    (53, "Arla yoghurt", 3),
    (45, "Oatly oat milk", 4),
    (33, "God Morgon juice", 2),
    (41, "Arla mjölk", 3),
    (12, "Galiamelone", 5),
    (11, "Cantaloup melon", 4),
    (9, "Limes", 8),
    (16, "Navel oranges", 6),
    (2, "Pink Lady apple", 5),
    (0, "Golden Delicious apple", 6),
    (3, "Red Delicious apples", 6),
    (25, "Pomegranate fruit", 6),
    (4, "Royal Gala apple", 4),
    (66, "Leeks", 7),
    (17, "Papayas", 7),
    (24, "Plums", 8),
    (18, "Passion fruits", 7),
    (75, "Sweet potatoes", 8),
    (-1, "Kohlrabi", 6),
    (-1, "Pears prickly", 4),
    (-1, "Pumpkins", 6),
    (-1, "Lychees", 7),
]
for i, (idx, q, n) in enumerate(EXTRA, 49):
    try:
        collect(i, idx, q, n)
    except Exception as e:
        print(i, "error", str(e)[:80])
