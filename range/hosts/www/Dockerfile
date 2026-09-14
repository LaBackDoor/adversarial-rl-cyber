FROM cyberrl-base:latest

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        apache2 php php-cli libapache2-mod-php php-pgsql postgresql-client curl \
    && rm -rf /var/lib/apt/lists/* \
    && a2enmod php8.2 rewrite \
    && rm -f /var/www/html/index.html

COPY html/ /var/www/html/
COPY apache-site.conf /etc/apache2/sites-available/000-default.conf
COPY supervisord.conf /etc/supervisor/conf.d/cyberrl.conf
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh \
    && mkdir -p /var/www/html/uploads \
    && chown -R www-data:www-data /var/www/html/uploads \
    && chmod 0777 /var/www/html/uploads

EXPOSE 22 80
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
