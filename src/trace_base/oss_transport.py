"""Shared signed-PUT headers; usable by the standard-library remote bootstrap."""
import urllib.request

ARCHIVE_CONTENT_TYPE = 'application/octet-stream'


def archive_put_request(url, payload):
    return urllib.request.Request(url, data=payload, method='PUT',
        headers={'Content-Type': ARCHIVE_CONTENT_TYPE})
