def order(on_hand, inbound):
    if on_hand + inbound >= 34:
        return 0
    need = 91 - (on_hand + inbound)
    boxes = (need + 12) // 13
    return boxes * 13

def forecast(days, daily, on_hand, inbound):
    projected = on_hand - days * (daily + 7)
    return order(projected, inbound)
