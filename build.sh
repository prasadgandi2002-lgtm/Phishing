
#!/usr/bin/env bash

set -o errexit

echo "Installing Python dependencies..."

python -m pip install --upgrade pip

pip install -r requirements.txt

echo "Collecting static files..."

python manage.py collectstatic --noinput

echo "Build completed successfully!"
