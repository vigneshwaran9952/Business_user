# urls.py
from django.urls import path
from .views import Business_users

urlpatterns = [
    path("Business_users/", Business_users, name="Business_users"),
]
