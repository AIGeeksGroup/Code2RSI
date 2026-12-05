from copy import deepcopy


def limit_images(messages, limit=5):
    positions = [(i, j) for i, message in enumerate(messages)
                 if isinstance(message.get('content'), list)
                 for j, part in enumerate(message['content'])
                 if isinstance(part, dict) and part.get('type') == 'image_url']
    if len(positions) <= limit:
        return messages, len(positions)
    if limit < 2:
        raise ValueError('Image history limit must preserve the first and latest images')
    keep = {positions[0], *positions[-(limit - 1):]}
    result = deepcopy(messages)
    for i, j in positions:
        if (i, j) not in keep:
            result[i]['content'][j] = {
                'type': 'text',
                'text': '[Earlier image omitted from this API request to meet the provider image limit. '
                        'Its surrounding text is retained; reopen the image if needed.]'}
    return result, len(positions)
