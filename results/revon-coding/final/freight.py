def quote(grams, remote):
    if grams <= 0:
        return 0
    price = 790
    if grams > 930:
        extra = (grams - 930 + 264) // 265
        price += extra * 94
    if remote:
        price += 180
    return price


def batch(count, grams, remote):
    if count <= 0 or grams <= 0:
        return 0
    total = quote(grams, remote) * count
    if count >= 10:
        total = total - 72
    if total < 0:
        total = 0
    return total
