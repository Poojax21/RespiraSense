from fastapi import APIRouter, HTTPException
from backend.models.schemas import UserCreate, UserLogin, UserResponse
from database.mongo_operations import create_user, verify_user

router = APIRouter()

@router.post("/register", response_model=UserResponse)
async def register(user: UserCreate):
    user_dict = user.dict()
    created = create_user(user_dict)
    if not created:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    return UserResponse(
        id=str(created["_id"]),
        name=created["name"],
        email=created["email"],
        role=created["role"]
    )

@router.post("/login", response_model=UserResponse)
async def login(user: UserLogin):
    verified = verify_user(user.email, user.password)
    if not verified:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    return UserResponse(
        id=str(verified["_id"]),
        name=verified["name"],
        email=verified["email"],
        role=verified["role"]
    )
